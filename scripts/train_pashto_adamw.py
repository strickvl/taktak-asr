#!/usr/bin/env python3
"""Dual-GPU DDP Zapformer v10 c6 trainer with AdamW + differential LRs + export-matched INT4 QAT."""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import k2
import torch
import torch.distributed as dist
import torch.nn as nn
from lhotse import CutSet, Fbank, FbankConfig, load_manifest_lazy
from lhotse.dataset import DynamicBucketingSampler, K2SpeechRecognitionDataset, OnTheFlyFeatures, PerturbSpeed, SpecAugment
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "upstream/tinyasr/train"
ZAP_DIR = TRAIN_DIR / "zapformer_v10"
SUP_DIR = TRAIN_DIR / "support"
TDT_DIR = SUP_DIR / "tdt"
for p in (str(ZAP_DIR), str(SUP_DIR), str(TDT_DIR), str(TRAIN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

NEW_HEAD_PREFIXES = (
    "decoder.embedding.",
    "joiner.output_linear.",
    "simple_am_proj.",
    "simple_lm_proj.",
    "lang_embed.",
    "lang_dec.",
)


def setup_env(tok_dir: Path, langs: str, tok_size: int = 1024) -> None:
    os.environ["V5_LANGS"] = langs
    os.environ["V5_TOK_DIR"] = str(tok_dir.resolve())
    os.environ["V5_TOK_SIZE"] = str(tok_size)
    os.environ["V5_OWN_PIECES"] = langs
    os.environ["V5_TOK_ALIAS"] = ""
    os.environ["LHOTSE_DUR_TOL"] = "30.0"


def build_model(recipe_path: Path, vocab_size: int, device: torch.device):
    import train as ztrain

    cfg = json.loads(recipe_path.read_text())
    parser = ztrain.get_parser()
    cli = []
    for k, v in cfg["args"].items():
        cli.extend([f"--{k}", str(v)])
    args, _ = parser.parse_known_args(cli)
    params = ztrain.get_params()
    params.update(vars(args))
    params.vocab_size = vocab_size
    params.blank_id = 0
    params.sos_id = 1
    params.eos_id = 1

    model = ztrain.get_model(params)
    model.use_zapformer = True
    model.zap_aux_loss_scale = float(cfg["args"].get("zap-aux-loss-scale", 0.05))
    model.lang_embed = nn.Embedding(16, int(str(params.encoder_dim).split(",")[0]))
    nn.init.zeros_(model.lang_embed.weight)
    if getattr(params, "lang_dec", 0):
        model.lang_dec = nn.Embedding(16, params.decoder_dim)
        nn.init.zeros_(model.lang_dec.weight)
    model.to(device)
    return model, params


def make_dataloaders(
    mix_path: Path,
    valid_path: Path,
    rank: int,
    world_size: int,
    max_duration: float,
    num_workers: int,
    seed: int,
    no_spec_aug: bool = False,
    speed_perturb: bool = False,
):
    from v9_data import RankShardManifest

    mix = json.loads(mix_path.read_text())
    if world_size > 1:
        srcs = [CutSet(RankShardManifest(f, rank, world_size)).repeat() for f in mix]
    else:
        srcs = [CutSet.from_jsonl_lazy(f).repeat() for f in mix]
    train_cuts = CutSet.mux(*srcs, weights=list(mix.values()), seed=seed + rank)
    train_cuts = train_cuts.filter(lambda c: 0.5 <= c.duration <= 30.0)

    cut_transforms = []
    if speed_perturb:
        cut_transforms.append(PerturbSpeed(factors=[0.95, 1.05], p=0.3))

    spec_aug = SpecAugment(
        time_warp_factor=80,
        num_frame_masks=2,
        features_mask_size=27,
        num_feature_masks=2,
        frames_mask_size=100,
        max_frames_mask_fraction=0.15,
    )
    train_ds = K2SpeechRecognitionDataset(
        input_strategy=OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80))),
        cut_transforms=cut_transforms,
        input_transforms=[] if no_spec_aug else [spec_aug],
        return_cuts=True,
    )
    train_sampler = DynamicBucketingSampler(
        train_cuts,
        max_duration=max_duration,
        shuffle=True,
        num_buckets=30,
        buffer_size=30 * 500,
        drop_last=True,
        world_size=1,
        rank=0,
    )
    train_dl = DataLoader(
        train_ds,
        sampler=train_sampler,
        batch_size=None,
        num_workers=num_workers,
        persistent_workers=True,
        pin_memory=True,
        prefetch_factor=4,
    )

    valid_cuts = load_manifest_lazy(valid_path).filter(lambda c: 0.5 <= c.duration <= 30.0)
    valid_ds = K2SpeechRecognitionDataset(
        input_strategy=OnTheFlyFeatures(Fbank(FbankConfig(num_mel_bins=80))),
        return_cuts=True,
    )
    valid_sampler = DynamicBucketingSampler(
        valid_cuts,
        max_duration=max_duration,
        shuffle=False,
        num_buckets=10,
        drop_last=False,
        world_size=world_size,
        rank=rank,
    )
    valid_dl = DataLoader(
        valid_ds,
        sampler=valid_sampler,
        batch_size=None,
        num_workers=2,
        pin_memory=True,
    )
    return train_dl, valid_dl


def forward_batch(model, batch, tok, lang_id_map, mask_table, device, *, is_training: bool):
    x = batch["inputs"].to(device, non_blocking=True)
    x_lens = batch["supervisions"]["num_frames"].to(device, non_blocking=True)
    texts = batch["supervisions"]["text"]
    langs = [c.supervisions[0].language for c in batch["supervisions"]["cut"]]
    y = k2.RaggedTensor([tok.encode(t, l) for t, l in zip(texts, langs)]).to(device)

    m = model.module if isinstance(model, DDP) else model
    lid = torch.tensor([lang_id_map[l] for l in langs], dtype=torch.int64, device=device)
    m._v5_lang = lid
    m._v5_mask = mask_table[lid]

    with torch.set_grad_enabled(is_training):
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sl, pl, *_ = model(
                x=x, x_lens=x_lens, y=y,
                prune_range=5, am_scale=0.0, lm_scale=0.0,
            )
            loss = sl + pl
    frames = float((x_lens // 4).sum().item())
    return loss, float(sl.detach().item()), float(pl.detach().item()), frames


@torch.no_grad()
def evaluate(model, valid_dl, tok, lang_id_map, mask_table, device, world_size: int) -> tuple[float, float, float]:
    """Evaluate under fixed deployment streaming geometry (chunk=16, left_context=128)."""
    m = model.module if isinstance(model, DDP) else model
    orig_cs = m.encoder.chunk_size
    orig_lc = m.encoder.left_context_frames
    model.eval()
    try:
        m.encoder.chunk_size = [16]
        m.encoder.left_context_frames = [128]
        tot_sl = tot_pl = tot_fr = 0.0
        for batch in valid_dl:
            _, sl, pl, fr = forward_batch(model, batch, tok, lang_id_map, mask_table, device, is_training=False)
            tot_sl += sl
            tot_pl += pl
            tot_fr += fr
    finally:
        m.encoder.chunk_size = orig_cs
        m.encoder.left_context_frames = orig_lc
        model.train()

    stats = torch.tensor([tot_sl, tot_pl, tot_fr], dtype=torch.float64, device=device)
    if world_size > 1:
        dist.all_reduce(stats, op=dist.ReduceOp.SUM)
    sl_avg = (stats[0] / stats[2].clamp(min=1)).item()
    pl_avg = (stats[1] / stats[2].clamp(min=1)).item()
    return sl_avg + pl_avg, sl_avg, pl_avg


def lr_mult(step: int, total_steps: int, warmup_steps: int, min_ratio: float = 0.03) -> float:
    if step < warmup_steps:
        return max(0.05, (step + 1) / max(1, warmup_steps))
    prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * prog))


def apply_qat(model: nn.Module) -> None:
    """Attach fake-quantization mirroring export_tzf_zapformer.py:155-183 1-to-1."""
    import torch.nn.utils.parametrize as P
    from fake_quant import fake_quant as _fq

    class _FQ(nn.Module):
        def __init__(self, bits: int, group: int):
            super().__init__()
            self.bits, self.group = bits, group

        def forward(self, w: torch.Tensor) -> torch.Tensor:
            return w + (_fq(w.detach(), self.bits, self.group) - w).detach()

    nq = collections.Counter()
    n_tensors = 0
    for mn, mod in list(model.named_modules()):
        w = mod._parameters.get("weight")
        if w is None:
            continue
        k = f"{mn}.weight"
        if k.startswith(("simple_am_proj.", "simple_lm_proj.", "ctc_output.")):
            continue
        quant = (
            w.ndim == 2
            and ".proj.weight" not in k
            and "rel_pos.weight" not in k
            and w.shape[1] % 16 == 0
            and w.shape[0] >= 64
        )
        if not quant:
            continue
        is_hi = k.startswith(("decoder.", "joiner.", "encoder_embed.", "lang_"))
        bits = 8 if (is_hi or w.shape[1] % 64 != 0) else 4
        group = (
            w.shape[1]
            if k in ("decoder.embedding.weight", "joiner.output_linear.weight", "encoder_embed.out.weight")
            else 64
        )
        if w.shape[1] % group != 0:
            group = w.shape[1]
        P.register_parametrization(mod, "weight", _FQ(bits, group))
        glabel = "row" if group == w.shape[1] else f"g{group}"
        nq[f"{bits}{glabel}"] += w.numel()
        n_tensors += 1
    summary = {k: f"{v / 1e6:.2f}M" for k, v in sorted(nq.items())}
    print(f"[QAT] export-matched on {n_tensors} tensors: {summary}", flush=True)


def save_clean_state(model: nn.Module, path: Path, step: int) -> None:
    m = model.module if isinstance(model, DDP) else model
    sd = {}
    for k, v in m.state_dict().items():
        if ".parametrizations." in k:
            if not k.endswith(".parametrizations.weight.original"):
                continue
            k = k.replace(".parametrizations.weight.original", ".weight")
        sd[k] = v.detach().cpu()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": sd, "batch_idx_train": step}, path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "configs/zapformer_ps.json")
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--tok-dir", type=Path, required=True)
    p.add_argument("--mix", type=Path, required=True)
    p.add_argument("--valid", type=Path, required=True)
    p.add_argument("--exp-dir", type=Path, required=True)
    p.add_argument("--langs", default="ps")
    p.add_argument("--steps", type=int, default=4500)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--lr-enc", type=float, default=4e-4)
    p.add_argument("--lr-head", type=float, default=2e-3)
    p.add_argument("--weight-decay", type=float, default=1e-2)
    p.add_argument("--max-duration", type=float, default=350.0)
    p.add_argument("--valid-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=500)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--qat", action="store_true")
    p.add_argument("--freeze-dec-join", action="store_true")
    p.add_argument("--freeze-encoder", action="store_true")
    p.add_argument("--no-spec-aug", action="store_true")
    p.add_argument("--speed-perturb", action="store_true")
    p.add_argument("--strict-init", action="store_true")
    args = p.parse_args()

    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        dist.init_process_group("nccl")
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    torch.manual_seed(args.seed + local_rank)

    setup_env(args.tok_dir, args.langs)
    import v5tok
    tok = v5tok.Tokenizer(str(args.tok_dir))
    langs_list = [x.strip() for x in args.langs.split(",") if x.strip()]
    lang_id_map = {l: i for i, l in enumerate(langs_list)}

    model, _ = build_model(args.config, tok.vocab_size, device)

    raw_ckpt = torch.load(args.init, map_location="cpu", weights_only=False)
    src_sd = raw_ckpt.get("model", raw_ckpt) if isinstance(raw_ckpt, dict) else raw_ckpt
    own_sd = model.state_dict()
    keep = {k: v for k, v in src_sd.items() if k in own_sd and own_sd[k].shape == v.shape}
    res = model.load_state_dict(keep, strict=False)
    if args.strict_init and (len(keep) != len(own_sd) or res.missing_keys):
        raise RuntimeError(f"strict_init failed: loaded {len(keep)}/{len(own_sd)}, missing={res.missing_keys[:5]}")
    if local_rank == 0:
        n_params = sum(p_.numel() for p_ in model.parameters())
        print(
            f"[init] loaded {len(keep)}/{len(own_sd)} tensors from {args.init} "
            f"(new={len(res.missing_keys)}: {sorted({k.partition(chr(46))[0] for k in res.missing_keys})}), "
            f"params={n_params:,}",
            flush=True,
        )

    if args.qat:
        apply_qat(model)
    if args.freeze_encoder:
        n_frz = 0
        for n, param in model.named_parameters():
            if n.startswith(("encoder.", "encoder_embed.")):
                param.requires_grad_(False)
                n_frz += 1
        if local_rank == 0:
            print(f"[freeze] froze {n_frz} encoder/encoder_embed params", flush=True)
    if args.freeze_dec_join:
        n_frz = 0
        for n, param in model.named_parameters():
            if n.startswith(("decoder.", "joiner.", "simple_")) or "lang_" in n:
                param.requires_grad_(False)
                n_frz += 1
        if local_rank == 0:
            print(f"[freeze] froze {n_frz} decoder/joiner/simple/lang params", flush=True)

    mask_table = torch.full((len(langs_list), tok.vocab_size), -1.0e4, device=device)
    for i, l in enumerate(langs_list):
        mask_table[i, :32] = 0.0
        a, b = tok.range(l)
        mask_table[i, a:b] = 0.0

    if world_size > 1:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=True)

    head_decay, head_nodecay, enc_decay, enc_nodecay = [], [], [], []
    for n, param in model.named_parameters():
        if not param.requires_grad:
            continue
        clean_n = n.removeprefix("module.")
        is_head = clean_n.startswith(NEW_HEAD_PREFIXES)
        no_decay = param.ndim < 2 or clean_n.endswith(".bias") or "norm" in clean_n or "scale" in clean_n
        if is_head:
            (head_nodecay if no_decay else head_decay).append(param)
        else:
            (enc_nodecay if no_decay else enc_decay).append(param)

    param_groups = [
        {"params": head_decay, "lr": args.lr_head, "base_lr": args.lr_head, "weight_decay": args.weight_decay},
        {"params": head_nodecay, "lr": args.lr_head, "base_lr": args.lr_head, "weight_decay": 0.0},
        {"params": enc_decay, "lr": args.lr_enc, "base_lr": args.lr_enc, "weight_decay": args.weight_decay},
        {"params": enc_nodecay, "lr": args.lr_enc, "base_lr": args.lr_enc, "weight_decay": 0.0},
    ]
    param_groups = [g for g in param_groups if g["params"]]
    optimizer = torch.optim.AdamW(param_groups, betas=(0.9, 0.98), eps=1e-8)

    train_dl, valid_dl = make_dataloaders(
        args.mix, args.valid, local_rank, world_size, args.max_duration, args.num_workers, args.seed,
        args.no_spec_aug, args.speed_perturb,
    )

    valid_history = []
    if local_rank == 0:
        args.exp_dir.mkdir(parents=True, exist_ok=True)
        vl, vsl, vpl = evaluate(model, valid_dl, tok, lang_id_map, mask_table, device, world_size)
        print(f"[step    0] VALID(16,128) loss={vl:.4f} simple={vsl:.4f} pruned={vpl:.4f}", flush=True)
        valid_history.append({"step": 0, "loss": vl, "simple": vsl, "pruned": vpl})
    else:
        evaluate(model, valid_dl, tok, lang_id_map, mask_table, device, world_size)

    model.train()
    best_valid = float("inf")
    t0 = time.perf_counter()
    win_sl = win_pl = win_fr = 0.0
    train_iter = iter(train_dl)

    for step in range(1, args.steps + 1):
        mult = lr_mult(step - 1, args.steps, args.warmup)
        for g in optimizer.param_groups:
            g["lr"] = g["base_lr"] * mult

        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_dl)
            batch = next(train_iter)

        optimizer.zero_grad(set_to_none=True)
        loss, sl, pl, fr = forward_batch(model, batch, tok, lang_id_map, mask_table, device, is_training=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()

        win_sl += sl
        win_pl += pl
        win_fr += fr

        if step % args.log_every == 0 and local_rank == 0:
            dt = time.perf_counter() - t0
            sl_a = win_sl / max(win_fr, 1.0)
            pl_a = win_pl / max(win_fr, 1.0)
            lr_h = optimizer.param_groups[0]["lr"]
            lr_e = optimizer.param_groups[-1]["lr"]
            print(
                f"[step {step:4d}/{args.steps}] train loss={sl_a+pl_a:.4f} simple={sl_a:.4f} pruned={pl_a:.4f} | "
                f"lr_h={lr_h:.2e} lr_e={lr_e:.2e} | {step/dt:.2f} step/s",
                flush=True,
            )
            win_sl = win_pl = win_fr = 0.0

        if (step % args.save_every == 0 or step == args.steps) and local_rank == 0:
            save_clean_state(model, args.exp_dir / f"checkpoint-{step}.pt", step)

        if step % args.valid_every == 0 or step == args.steps:
            vl, vsl, vpl = evaluate(model, valid_dl, tok, lang_id_map, mask_table, device, world_size)
            if local_rank == 0:
                print(f"[step {step:4d}] VALID(16,128) loss={vl:.4f} simple={vsl:.4f} pruned={vpl:.4f}", flush=True)
                valid_history.append({"step": step, "loss": vl, "simple": vsl, "pruned": vpl})
                (args.exp_dir / "valid_history.json").write_text(json.dumps(valid_history, indent=2) + "\n")
                if vl < best_valid:
                    best_valid = vl
                    save_clean_state(model, args.exp_dir / "best.pt", step)

    if world_size > 1:
        dist.destroy_process_group()
    if local_rank == 0:
        print(f"[DONE] best_valid={best_valid:.4f} exp_dir={args.exp_dir}", flush=True)


if __name__ == "__main__":
    main()
