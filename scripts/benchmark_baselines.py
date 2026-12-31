#!/usr/bin/env python3
"""Head-to-head Pashto ASR benchmark on the exact 6 held-out manifests using normalize_pashto.py."""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf
import torch
from transformers import AutoModelForCTC, AutoModelForSpeechSeq2Seq, AutoProcessor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_pashto import has_digits, normalize_for_eval

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = [
    ROOT / "data/manifests/test_fleurs.jsonl",
    ROOT / "data/manifests/test_cv22_clean.jsonl",
    ROOT / "data/manifests/test_cv26.jsonl",
    ROOT / "data/manifests/test_omni_pbt.jsonl",
    ROOT / "data/manifests/test_omni_pbu.jsonl",
    ROOT / "data/manifests/test_omni_pst.jsonl",
]


def load_audio_16k(path: Path) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz, got {sr} for {path}")
    return np.ascontiguousarray(data.mean(axis=1), dtype=np.float32)


def load_model_and_proc(model_id: str, kind: str, device: str, dtype: torch.dtype):
    proc = AutoProcessor.from_pretrained(model_id)
    if kind == "whisper":
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, dtype=dtype, low_cpu_mem_usage=True
        ).to(device).eval()
    elif kind == "ctc":
        model = AutoModelForCTC.from_pretrained(
            model_id, dtype=dtype, low_cpu_mem_usage=True
        ).to(device).eval()
    else:
        raise ValueError(f"Unknown kind: {kind}")
    n_params = sum(p.numel() for p in model.parameters())
    return model, proc, n_params


@torch.no_grad()
def transcribe_batch(
    model, proc, kind: str, arrays: list[np.ndarray], device: str, dtype: torch.dtype, model_id: str
) -> list[str]:
    if kind == "whisper":
        feats = proc.feature_extractor(
            arrays, sampling_rate=16000, return_tensors="pt"
        ).input_features.to(device=device, dtype=dtype)
        gen_kwargs = {"max_new_tokens": 256, "num_beams": 1}
        # Respect model language config: set pashto/transcribe for multilingual Whisper models
        if "whisper-tiny" in model_id or "whisper-small" in model_id or "whisper-large-v3" in model_id or "Katib" in model_id or "pashto" in model_id.lower():
            try:
                gen_kwargs["language"] = "ps"
                gen_kwargs["task"] = "transcribe"
                ids = model.generate(feats, **gen_kwargs)
            except Exception:
                gen_kwargs.pop("language", None)
                gen_kwargs.pop("task", None)
                ids = model.generate(feats, **gen_kwargs)
        else:
            ids = model.generate(feats, **gen_kwargs)
        return proc.tokenizer.batch_decode(ids, skip_special_tokens=True)
    else:
        inputs = proc(arrays, sampling_rate=16000, return_tensors="pt", padding=True)
        vals = inputs["input_values"].to(device=device, dtype=dtype)
        attn = inputs.get("attention_mask")
        if attn is not None:
            attn = attn.to(device=device)
            logits = model(input_values=vals, attention_mask=attn).logits
        else:
            logits = model(input_values=vals).logits
        pred_ids = torch.argmax(logits, dim=-1)
        if "omniasr" in model_id.lower():
            blank_id = getattr(model.config, "ctc_zero_infinity", None)
            blank = getattr(model.config, "pad_token_id", 0)
            # OmniASRForCTC uses token 0 (<s>) as CTC blank
            blank = 0
            out_texts = []
            for seq in pred_ids.cpu().tolist():
                collapsed = []
                prev = -1
                for tid in seq:
                    if tid != prev:
                        if tid != blank:
                            collapsed.append(tid)
                        prev = tid
                out_texts.append(proc.tokenizer.decode(collapsed, skip_special_tokens=True))
            return out_texts
        return proc.batch_decode(pred_ids)


def measure_cpu_speed(model_id: str, kind: str, sample_arrays: list[np.ndarray], total_audio_s: float) -> float:
    """Measure real 4-thread CPU real-time speed on the same machine as TinyASR."""
    torch.set_num_threads(4)
    model, proc, _ = load_model_and_proc(model_id, kind, "cpu", torch.float32)
    # Warmup 1 clip
    _ = transcribe_batch(model, proc, kind, sample_arrays[:1], "cpu", torch.float32, model_id)
    t0 = time.perf_counter()
    for arr in sample_arrays:
        _ = transcribe_batch(model, proc, kind, [arr], "cpu", torch.float32, model_id)
    elapsed = time.perf_counter() - t0
    del model, proc
    gc.collect()
    return total_audio_s / max(elapsed, 1e-6)


def eval_model(
    model_id: str,
    slug: str,
    kind: str,
    *,
    batch_size: int,
    limit: int,
    out_json: Path,
    preds_dir: Path | None,
    bench_cpu: bool,
) -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"\n=== [{slug}] Loading {model_id} ({kind}) on {device} ({dtype}) ===", flush=True)
    t_load = time.perf_counter()
    model, proc, n_params = load_model_and_proc(model_id, kind, device, dtype)
    fp16_mb = n_params * 2 / (1024 * 1024)
    print(f"  Loaded {n_params/1e6:.1f}M params (~{fp16_mb:.0f} MiB fp16) in {time.perf_counter()-t_load:.1f}s", flush=True)

    results = []
    cpu_sample_arrays = []
    cpu_sample_audio_s = 0.0

    for manifest in MANIFESTS:
        rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
        if limit > 0:
            rows = rows[:limit]
        # Sort by duration proxy (file size) for efficient batching, then restore order
        paths = [(manifest.resolve().parent / r["audio"]).resolve() for r in rows]
        order = sorted(range(len(rows)), key=lambda i: paths[i].stat().st_size)

        hyps = [""] * len(rows)
        audio_secs = [0.0] * len(rows)
        t0 = time.perf_counter()
        for start in range(0, len(order), batch_size):
            idxs = order[start : start + batch_size]
            arrs = [load_audio_16k(paths[i]) for i in idxs]
            for i, a in zip(idxs, arrs):
                audio_secs[i] = len(a) / 16000.0
                if manifest.stem == "test_omni_pst" and len(cpu_sample_arrays) < 6 and len(a) / 16000.0 <= 25.0:
                    cpu_sample_arrays.append(a)
                    cpu_sample_audio_s += len(a) / 16000.0
            outs = transcribe_batch(model, proc, kind, arrs, device, dtype, model_id)
            for i, txt in zip(idxs, outs):
                hyps[i] = txt.strip()
        elapsed = time.perf_counter() - t0
        tot_audio = sum(audio_secs)

        refs_norm, hyps_norm = [], []
        refs_strict, hyps_strict = [], []
        refs_nd, hyps_nd = [], []
        all_preds = []
        for r, hyp, a_s in zip(rows, hyps, audio_secs):
            ref = r["text"]
            rn = normalize_for_eval(ref, strict=False)
            hn = normalize_for_eval(hyp, strict=False)
            rs = normalize_for_eval(ref, strict=True)
            hs = normalize_for_eval(hyp, strict=True)
            if rn:
                refs_norm.append(rn)
                hyps_norm.append(hn)
                if not has_digits(ref):
                    refs_nd.append(rn)
                    hyps_nd.append(hn)
            if rs:
                refs_strict.append(rs)
                hyps_strict.append(hs)
            all_preds.append({"id": r.get("id", ""), "ref": ref, "hyp": hyp, "audio_s": round(a_s, 3)})

        if preds_dir is not None:
            preds_dir.mkdir(parents=True, exist_ok=True)
            with (preds_dir / f"{manifest.stem}.preds.jsonl").open("w", encoding="utf-8") as f:
                for item in all_preds:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")

        res = {
            "name": manifest.stem,
            "n": len(rows),
            "audio_s": round(tot_audio, 2),
            "gpu_elapsed_s": round(elapsed, 2),
            "gpu_speed_x": round(tot_audio / max(elapsed, 1e-6), 1),
            "norm_wer": round(100.0 * jiwer.wer(refs_norm, hyps_norm), 2),
            "norm_cer": round(100.0 * jiwer.cer(refs_norm, hyps_norm), 2),
            "nodigit_norm_wer": round(100.0 * jiwer.wer(refs_nd, hyps_nd), 2) if refs_nd else 0.0,
            "strict_wer": round(100.0 * jiwer.wer(refs_strict, hyps_strict), 2),
            "strict_cer": round(100.0 * jiwer.cer(refs_strict, hyps_strict), 2),
            "samples": [(all_preds[i]["id"], all_preds[i]["ref"], all_preds[i]["hyp"]) for i in range(min(2, len(all_preds)))],
        }
        results.append(res)
        print(
            f"  [{res['name']:16s}] Norm WER={res['norm_wer']:6.2f}% | Norm CER={res['norm_cer']:5.2f}% | "
            f"Strict WER={res['strict_wer']:6.2f}% | GPU={res['gpu_speed_x']:5.1f}x RT",
            flush=True,
        )

    del model, proc
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cpu_speed_x = None
    if bench_cpu and cpu_sample_arrays:
        print(f"  Measuring 4-thread CPU speed on {len(cpu_sample_arrays)} clips ({cpu_sample_audio_s:.1f}s)...", flush=True)
        cpu_speed_x = round(measure_cpu_speed(model_id, kind, cpu_sample_arrays, cpu_sample_audio_s), 2)
        print(f"  4-thread CPU speed: {cpu_speed_x:.2f}x realtime", flush=True)

    core5 = [r for r in results if r["name"] != "test_cv26"]
    def avg(bs):
        return {
            "n": sum(b["n"] for b in bs),
            "norm_wer": round(sum(b["norm_wer"] for b in bs) / len(bs), 2),
            "norm_cer": round(sum(b["norm_cer"] for b in bs) / len(bs), 2),
            "strict_wer": round(sum(b["strict_wer"] for b in bs) / len(bs), 2),
            "strict_cer": round(sum(b["strict_cer"] for b in bs) / len(bs), 2),
        }

    out = {
        "slug": slug,
        "model_id": model_id,
        "kind": kind,
        "params_m": round(n_params / 1e6, 1),
        "fp16_mib": round(fp16_mb, 1),
        "cpu_speed_x": cpu_speed_x,
        "core5_macro_avg": avg(core5),
        "public6_macro_avg": avg(results),
        "benchmarks": results,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"  [DONE {slug}] 6-bench Norm WER={out['public6_macro_avg']['norm_wer']:.2f}% | CER={out['public6_macro_avg']['norm_cer']:.2f}% | CPU={cpu_speed_x}x RT", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model-id", required=True)
    p.add_argument("--slug", required=True)
    p.add_argument("--kind", choices=["whisper", "ctc"], required=True)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--out-json", type=Path, required=True)
    p.add_argument("--preds-dir", type=Path, default=None)
    p.add_argument("--bench-cpu", action="store_true")
    args = p.parse_args()
    eval_model(
        args.model_id, args.slug, args.kind,
        batch_size=args.batch_size, limit=args.limit,
        out_json=args.out_json, preds_dir=args.preds_dir, bench_cpu=args.bench_cpu,
    )


if __name__ == "__main__":
    main()
