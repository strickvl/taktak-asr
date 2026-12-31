#!/usr/bin/env python3
"""Filter, deduplicate, and prepare CV26 preprocessed Pashto + v2 duration-balanced mixture."""
from __future__ import annotations

import concurrent.futures
import csv
import gzip
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_from_disk
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "upstream/tinyasr/train/support"))

from normalize_pashto import clean_for_training, is_valid_pashto, normalize_for_eval


def load_cv22_speaker_maps() -> tuple[dict[str, str], set[str], set[str]]:
    """Return (clip_stem -> client_id, eval_client_ids, eval_clip_stems) from CV22 TSVs."""
    clip_to_speaker: dict[str, str] = {}
    eval_speakers: set[str] = set()
    eval_stems: set[str] = set()
    for split_name in ["dev", "test", "train", "validated", "other"]:
        fp = hf_hub_download("fsicoli/common_voice_22_0", f"transcript/ps/{split_name}.tsv", repo_type="dataset")
        with open(fp, encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                stem = Path(row["path"]).stem
                cid = row["client_id"]
                clip_to_speaker[stem] = cid
                if split_name in ("dev", "test"):
                    eval_speakers.add(cid)
                    eval_stems.add(stem)
    return clip_to_speaker, eval_speakers, eval_stems


def load_blocked_eval_texts() -> set[str]:
    blocked: set[str] = set()
    for mp in sorted(list((ROOT / "data/manifests").glob("test_*.jsonl")) + list((ROOT / "data/manifests").glob("local_*.jsonl"))):
        for line in mp.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            nt = normalize_for_eval(r.get("text", ""), strict=False)
            if nt:
                blocked.add(nt)
    for vp in [ROOT / "data/cuts/valid.jsonl.gz", ROOT / "data/cuts/clean_valid.jsonl.gz"]:
        if vp.exists():
            with gzip.open(vp, "rt", encoding="utf-8") as f:
                for line in f:
                    c = json.loads(line)
                    for s in c.get("supervisions", []):
                        nt = normalize_for_eval(s.get("text", ""), strict=False)
                        if nt:
                            blocked.add(nt)
    return blocked


def write_flac_task(args: tuple[bytes, str]) -> tuple[str, float]:
    pcm_bytes, out_path = args
    arr = np.frombuffer(pcm_bytes, dtype=np.int16)
    sf.write(out_path, arr, 16000, subtype="PCM_16", format="FLAC")
    return out_path, len(arr) / 16000.0


def make_cut(uid: str, audio_path: Path, dur: float, text: str) -> dict:
    num_samples = int(round(dur * 16000))
    return {
        "id": uid,
        "start": 0.0,
        "duration": round(dur, 4),
        "channel": 0,
        "supervisions": [
            {
                "id": uid,
                "recording_id": uid,
                "start": 0.0,
                "duration": round(dur, 4),
                "channel": 0,
                "text": text,
                "language": "ps",
            }
        ],
        "recording": {
            "id": uid,
            "sources": [{"type": "file", "channels": [0], "source": str(audio_path.resolve())}],
            "sampling_rate": 16000,
            "num_samples": num_samples,
            "duration": round(dur, 4),
            "channel_ids": [0],
        },
        "type": "MonoCut",
    }


def main() -> None:
    t0 = time.time()
    cv26_dir = ROOT / "data/raw/cv26/extracted"
    ds = load_from_disk(str(cv26_dir))
    print("Loaded CV26 splits:", {k: len(v) for k, v in ds.items()}, flush=True)

    # Setup v5tok tokenizer to check <unk> rate
    os.environ["V5_LANGS"] = "ps"
    os.environ["V5_TOK_DIR"] = str((ROOT / "data/tok_v2").resolve())
    os.environ["V5_TOK_SIZE"] = "1024"
    os.environ["V5_OWN_PIECES"] = "ps"
    os.environ["V5_TOK_ALIAS"] = ""
    import v5tok
    tok = v5tok.Tokenizer(str(ROOT / "data/tok_v2"))

    clip_to_speaker, eval_speakers, eval_stems = load_cv22_speaker_maps()
    blocked_texts = load_blocked_eval_texts()
    print(f"Loaded CV22 maps: {len(clip_to_speaker)} clips, {len(eval_speakers)} eval speakers, {len(blocked_texts)} blocked eval norm texts", flush=True)

    # Audit CV26 dev/test overlap with train and add CV26 dev/test stems/texts to blocklist
    cv26_eval_stems = set()
    for sp in ("dev", "test"):
        if sp in ds:
            for row in ds[sp].select_columns(["clip_id", "sentence"]):
                cv26_eval_stems.add(Path(row["clip_id"]).stem)
                nt = normalize_for_eval(row["sentence"], strict=False)
                if nt:
                    blocked_texts.add(nt)
    eval_stems |= cv26_eval_stems
    print(f"Total blocked eval stems (CV22+CV26 dev/test): {len(eval_stems)}, total blocked norm texts: {len(blocked_texts)}", flush=True)

    # Pass 1: metadata-only filter on CV26 train (super fast — skip loading audio column!)
    meta = ds["train"].select_columns(["clip_id", "sentence", "length"])
    stats = Counter()
    candidates = []  # (idx, stem, cleaned_text, norm_text, dur, speaker_or_none)
    for i, row in enumerate(meta):
        stem = Path(row["clip_id"]).stem
        if stem in eval_stems:
            stats["drop_eval_stem"] += 1
            continue
        spk = clip_to_speaker.get(stem)
        if spk is not None and spk in eval_speakers:
            stats["drop_eval_speaker"] += 1
            continue
        dur = float(row["length"]) / 16000.0
        if not (0.8 <= dur <= 30.0):
            stats["drop_dur"] += 1
            continue
        cleaned = clean_for_training(row["sentence"])
        if not is_valid_pashto(cleaned):
            stats["drop_invalid_pashto"] += 1
            continue
        cps = len(cleaned) / dur
        if not (2.0 <= cps <= 30.0):
            stats["drop_cps"] += 1
            continue
        nt = normalize_for_eval(cleaned, strict=False)
        if nt in blocked_texts:
            stats["drop_eval_text"] += 1
            continue
        ids = tok.encode(cleaned, "ps")
        if not ids or 2 in ids:  # 2 is <unk> in SentencePiece
            stats["drop_unk"] += 1
            continue
        candidates.append((i, stem, cleaned, nt, dur, spk))

    # Cap at 4 recordings per unique normalized sentence, preferring distinct known speakers first
    rng = random.Random(42)
    rng.shuffle(candidates)
    sent_counts: Counter[str] = Counter()
    sent_speakers: dict[str, set[str]] = {}
    selected = []
    # Sort so known-speaker entries get checked first for speaker diversity, while still shuffled
    candidates_known = [c for c in candidates if c[5] is not None]
    candidates_unknown = [c for c in candidates if c[5] is None]
    for c in candidates_known + candidates_unknown:
        i, stem, cleaned, nt, dur, spk = c
        if sent_counts[nt] >= 4:
            stats["drop_sent_cap"] += 1
            continue
        if spk is not None:
            spks = sent_speakers.setdefault(nt, set())
            if spk in spks:
                stats["drop_same_spk_same_sent"] += 1
                continue
            spks.add(spk)
        sent_counts[nt] += 1
        selected.append(c)
        if spk is not None:
            stats["kept_known_non_eval_spk"] += 1
        else:
            stats["kept_unknown_post_cv22_spk"] += 1

    print(f"CV26 filter stats ({time.time()-t0:.1f}s):", dict(stats), flush=True)
    print(f"Selected {len(selected)} CV26 clips ({sum(c[4] for c in selected)/3600:.2f}h, {len(sent_counts)} unique norm sentences)", flush=True)

    # Pass 2: write FLACs in 256 buckets in parallel
    out_audio_root = ROOT / "data/audio/cv26_train"
    for b in range(256):
        (out_audio_root / f"{b:02x}").mkdir(parents=True, exist_ok=True)

    # Sort selected by Arrow index for fast sequential Arrow reads
    selected.sort(key=lambda c: c[0])
    train_ds = ds["train"]
    kept_cv26_stems = set()
    cuts = []
    batch_tasks = []
    batch_meta = []

    def flush_batch(pool):
        if not batch_tasks:
            return
        for (out_p, dur), (uid, cleaned) in zip(pool.map(write_flac_task, batch_tasks, chunksize=32), batch_meta):
            cuts.append(make_cut(uid, Path(out_p), dur, cleaned))
        batch_tasks.clear()
        batch_meta.clear()

    t_w = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=20) as pool:
        for k, (idx, stem, cleaned, nt, dur, spk) in enumerate(selected):
            uid = f"cv26_{stem}"
            kept_cv26_stems.add(stem)
            bucket = f"{hash(stem) & 0xff:02x}"
            out_p = out_audio_root / bucket / f"{uid}.flac"
            if out_p.exists() and out_p.stat().st_size > 100:
                cuts.append(make_cut(uid, out_p, dur, cleaned))
            else:
                pcm_bytes = train_ds[idx]["audio"]
                batch_tasks.append((pcm_bytes, str(out_p)))
                batch_meta.append((uid, cleaned))
                if len(batch_tasks) >= 4000:
                    flush_batch(pool)
                    print(f"  wrote {k+1}/{len(selected)} FLACs ({time.time()-t_w:.1f}s)", flush=True)
        flush_batch(pool)

    # Shuffle cuts before saving so DDP RankShardManifest splits evenly
    rng.shuffle(cuts)
    cv26_cut_path = ROOT / "data/cuts/cv26_train.jsonl.gz"
    with gzip.open(cv26_cut_path, "wt", encoding="utf-8") as f:
        for c in cuts:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    cv26_h = sum(c["duration"] for c in cuts) / 3600.0
    print(f"Saved {cv26_cut_path}: {len(cuts)} cuts, {cv26_h:.2f}h ({time.time()-t_w:.1f}s)", flush=True)

    # Pass 3: Deduplicate old CV cuts (clean_cv22_other_train, clean_cv20_train, clean_cv22_train)
    # against CV26 clip stems + cap at 2 per norm sentence (respecting existing CV26 cap of 4)
    old_cuts = []
    old_sent_counts: Counter[str] = Counter()
    old_dropped = Counter()
    for fn in ["clean_cv22_other_train.jsonl.gz", "clean_cv20_train.jsonl.gz", "clean_cv22_train.jsonl.gz"]:
        with gzip.open(ROOT / "data/cuts" / fn, "rt", encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                cid = c["id"]
                # Extract common_voice_ps_XXXX stem if present
                stem = cid.split("_", 2)[-1] if "common_voice_ps_" in cid else cid
                if stem in kept_cv26_stems or stem in eval_stems:
                    old_dropped["dup_stem"] += 1
                    continue
                txt = c["supervisions"][0]["text"]
                nt = normalize_for_eval(txt, strict=False)
                if nt in blocked_texts:
                    old_dropped["eval_text"] += 1
                    continue
                if sent_counts[nt] + old_sent_counts[nt] >= 4 or old_sent_counts[nt] >= 2:
                    old_dropped["sent_cap"] += 1
                    continue
                ids = tok.encode(txt, "ps")
                if not ids or 2 in ids:
                    old_dropped["unk"] += 1
                    continue
                old_sent_counts[nt] += 1
                old_cuts.append(c)

    rng.shuffle(old_cuts)
    old_cut_path = ROOT / "data/cuts/cv_old_dedup_train.jsonl.gz"
    with gzip.open(old_cut_path, "wt", encoding="utf-8") as f:
        for c in old_cuts:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    old_h = sum(c["duration"] for c in old_cuts) / 3600.0
    print(f"Saved {old_cut_path}: {len(old_cuts)} cuts, {old_h:.2f}h (dropped={dict(old_dropped)})", flush=True)

    # Pass 4: Build duration-balanced mix_v4.json
    # Target audio duration shares: 58% CV26, 20% Omni, 14% FLEURS, 8% old dedup CV
    targets = {
        "data/cuts/cv26_train.jsonl.gz": 0.58,
        "data/cuts/clean_omni_train.jsonl.gz": 0.20,
        "data/cuts/clean_fleurs_train.jsonl.gz": 0.14,
        "data/cuts/cv_old_dedup_train.jsonl.gz": 0.08,
    }
    raw_weights = {}
    summary = {}
    for rel, target_share in targets.items():
        durs = []
        with gzip.open(ROOT / rel, "rt", encoding="utf-8") as f:
            for line in f:
                durs.append(json.loads(line)["duration"])
        mean_dur = sum(durs) / max(len(durs), 1)
        raw_weights[rel] = target_share / mean_dur
        summary[rel] = {"clips": len(durs), "hours": round(sum(durs) / 3600.0, 2), "mean_s": round(mean_dur, 2), "target_audio_share": target_share}
    z = sum(raw_weights.values())
    mix_v4 = {k: round(v / z, 6) for k, v in raw_weights.items()}
    (ROOT / "data/cuts/mix_v4.json").write_text(json.dumps(mix_v4, indent=2) + "\n")
    (ROOT / "data/cuts/mix_v4_stats.json").write_text(json.dumps({"cv26_filter_stats": dict(stats), "sources": summary, "mix_v4_utterance_weights": mix_v4}, indent=2) + "\n")
    print("\n=== mix_v4.json summary ===")
    print(json.dumps(summary, indent=2))
    print("mix_v4 utterance weights:", mix_v4)


if __name__ == "__main__":
    main()
