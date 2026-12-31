#!/usr/bin/env python3
"""Align & slice long-form CC0 Common Voice Spontaneous Speech 6.0 train audio into clean 8-26s cuts
using our clean-room ps_tinyasr_v1 word timestamps as boundary anchors (100% human CC0 transcripts kept)."""
from __future__ import annotations

import concurrent.futures
import csv
import difflib
import gzip
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import av
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "upstream/tinyasr/train/support"))
from normalize_pashto import clean_for_training, is_valid_pashto, normalize_for_eval

MODEL_GZ = ROOT / "models/ps_tinyasr_v1.tzf.gz"  # 100% clean Apache-2.0/CC0/CC-BY-4.0 lineage
BIN = ROOT / "tools/tinyasr-eval/target/release/tinyasr-eval"
VAD = ROOT / "upstream/tinyasr/models/silero_vad.onnx"
SPS_ROOT = ROOT / "data/raw/cv_spontaneous/sps-corpus-6.0-2026-12-04-ps"
OUT_AUDIO = ROOT / "data/audio/cv_spontaneous_aligned"


def decode_16k(path: Path) -> np.ndarray:
    chunks = []
    with av.open(str(path)) as container:
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype="<f4")
    return np.ascontiguousarray(np.concatenate(chunks), dtype="<f4")


def align_worker(args: tuple[int, str, list[dict]]) -> list[dict]:
    worker_id, tzf_path, rows = args
    os.environ["V5_LANGS"] = "ps"
    os.environ["V5_TOK_DIR"] = str((ROOT / "data/tok_v2").resolve())
    os.environ["V5_TOK_SIZE"] = "1024"
    os.environ["V5_OWN_PIECES"] = "ps"
    os.environ["V5_TOK_ALIAS"] = ""
    import v5tok
    tok = v5tok.Tokenizer(str(ROOT / "data/tok_v2"))

    proc = subprocess.Popen(
        [str(BIN), tzf_path, str(VAD), "ps", "4", "4", "1"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=False,
    )
    assert proc.stdin is not None and proc.stdout is not None
    cuts = []

    for idx, r in enumerate(rows):
        mp3 = SPS_ROOT / "audios" / r["audio_file"]
        if not mp3.exists():
            continue
        ref_clean = clean_for_training(r["transcription"])
        if not is_valid_pashto(ref_clean):
            continue
        ref_words = ref_clean.split()
        ref_norm = [normalize_for_eval(w, strict=False) for w in ref_words]
        if len(ref_words) < 10:
            continue

        pcm = decode_16k(mp3)
        dur_total = len(pcm) / 16000.0
        if dur_total < 30.0:
            continue

        proc.stdin.write(struct.pack("<I", len(pcm)))
        proc.stdin.write(pcm.tobytes())
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            break
        res = json.loads(line.decode("utf-8"))
        words = res.get("words") or []
        if len(words) < 10:
            continue
        hyp_norm = [normalize_for_eval(w["t"], strict=False) for w in words]

        # Find exact anchor blocks (length >= 2 consecutive normalized words)
        sm = difflib.SequenceMatcher(None, ref_norm, hyp_norm, autojunk=False)
        anchors = []  # (ref_i, hyp_j, size, start_s, end_s)
        for a, b, sz in sm.get_matching_blocks():
            if sz >= 2:
                anchors.append((a, b, sz, float(words[b]["s"]), float(words[b + sz - 1]["e"])))
        if len(anchors) < 2:
            continue

        # Greedily form non-overlapping 8-26s segments pinned by anchor blocks on both ends
        cur = 0
        seg_idx = 0
        while cur < len(anchors) - 1:
            a0, b0, sz0, s0, _ = anchors[cur]
            best_nxt = None
            for nxt in range(cur + 1, len(anchors)):
                a1, b1, sz1, _, e1 = anchors[nxt]
                seg_dur = e1 - s0
                if seg_dur < 8.0:
                    continue
                if seg_dur > 26.0:
                    break
                best_nxt = nxt
            if best_nxt is None:
                cur += 1
                continue

            a1, b1, sz1, _, e1 = anchors[best_nxt]
            seg_ref_words = ref_words[a0 : a1 + sz1]
            seg_ref_norm = ref_norm[a0 : a1 + sz1]
            seg_hyp_norm = hyp_norm[b0 : b1 + sz1]
            ratio = difflib.SequenceMatcher(None, seg_ref_norm, seg_hyp_norm, autojunk=False).ratio()

            t_start = max(0.0, s0 - 0.12)
            t_end = min(dur_total, e1 + 0.18)
            seg_dur = t_end - t_start
            seg_text = " ".join(seg_ref_words).strip()
            cps = len(seg_text) / max(seg_dur, 1e-3)

            if ratio >= 0.50 and 6.0 <= seg_dur <= 28.0 and 4.5 <= cps <= 17.5 and is_valid_pashto(seg_text):
                ids = tok.encode(seg_text, "ps")
                if ids and 2 not in ids:
                    aid = r["audio_id"]
                    uid = f"sps_al_{aid}_{seg_idx:02d}"
                    dst = OUT_AUDIO / f"{uid}.flac"
                    s_idx = int(round(t_start * 16000))
                    e_idx = int(round(t_end * 16000))
                    seg_pcm = pcm[s_idx:e_idx]
                    sf.write(str(dst), seg_pcm, 16000, subtype="PCM_16", format="FLAC")
                    real_dur = len(seg_pcm) / 16000.0
                    cuts.append({
                        "id": uid, "start": 0.0, "duration": round(real_dur, 4), "channel": 0,
                        "supervisions": [{"id": uid, "recording_id": uid, "start": 0.0, "duration": round(real_dur, 4), "channel": 0, "text": seg_text, "language": "ps"}],
                        "recording": {"id": uid, "sources": [{"type": "file", "channels": [0], "source": str(dst.resolve())}], "sampling_rate": 16000, "num_samples": len(seg_pcm), "duration": round(real_dur, 4), "channel_ids": [0]},
                        "type": "MonoCut",
                    })
                    seg_idx += 1
            cur = best_nxt

        if (idx + 1) % 50 == 0:
            print(f"  [worker {worker_id}] processed {idx+1}/{len(rows)} monologues -> {len(cuts)} aligned cuts", flush=True)

    proc.stdin.close()
    proc.wait()
    return cuts


def main() -> None:
    t0 = time.time()
    OUT_AUDIO.mkdir(parents=True, exist_ok=True)
    long_rows = []
    with open(SPS_ROOT / "ss-corpus-ps.tsv", encoding="utf-8") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r.get("split") != "train":
                continue
            txt = (r.get("transcription") or "").strip()
            if not txt:
                continue
            dur = float(r.get("duration_ms") or 0) / 1000.0
            cps = float(r.get("char_per_sec") or 0)
            if dur > 30.0 and 4.0 <= cps <= 18.0:
                long_rows.append(r)

    print(f"Aligning {len(long_rows)} long-form CC0 Spontaneous Speech train monologues across 4 workers...", flush=True)
    with tempfile.NamedTemporaryFile(suffix=".tzf", delete=False) as tf:
        with gzip.open(MODEL_GZ, "rb") as src:
            tf.write(src.read())
        tzf_path = tf.name

    try:
        shards = [long_rows[i::4] for i in range(4)]
        all_aligned = []
        with concurrent.futures.ProcessPoolExecutor(max_workers=4) as pool:
            for res in pool.map(align_worker, [(i, tzf_path, shards[i]) for i in range(4)]):
                all_aligned.extend(res)
    finally:
        Path(tzf_path).unlink(missing_ok=True)

    # Combine with existing <=30s short spontaneous cuts
    short_cuts = []
    with gzip.open(ROOT / "data/cuts/cv_spontaneous_train.jsonl.gz", "rt", encoding="utf-8") as f:
        for line in f:
            short_cuts.append(json.loads(line))

    combined = short_cuts + all_aligned
    out_path = ROOT / "data/cuts/cv_spontaneous_all_train.jsonl.gz"
    with gzip.open(out_path, "wt", encoding="utf-8") as f:
        for c in combined:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    al_h = sum(c["duration"] for c in all_aligned) / 3600.0
    tot_h = sum(c["duration"] for c in combined) / 3600.0
    print(f"DONE in {time.time()-t0:.1f}s: aligned={len(all_aligned)} cuts ({al_h:.2f}h) + short={len(short_cuts)} -> total={len(combined)} cuts ({tot_h:.2f}h) saved to {out_path}", flush=True)


if __name__ == "__main__":
    main()
