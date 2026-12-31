#!/usr/bin/env python3
"""Rigorous alternating A/B speed + exactness benchmark for tinyasr-eval binaries.

Follows benchmark-checklist:
- Preloads audio PCM into memory once (no disk/FLAC decode jitter).
- Alternates A, B, A, B, ... across >= N runs (default 5) to eliminate thermal/cache drift.
- Verifies zero errors and compares every single transcript + Norm WER against A.
- Reports median and min-max range of both wall time and realtime factor (xRT).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import struct
import subprocess
import sys
import time
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_pashto import normalize_for_eval


def load_clips(manifest: Path, limit: int) -> list[tuple[str, bytes, float, str]]:
    rows = [json.loads(l) for l in manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
    if limit > 0:
        rows = rows[:limit]
    clips = []
    for row in rows:
        p = (manifest.resolve().parent / row["audio"]).resolve()
        data, sr = sf.read(p, dtype="float32", always_2d=True)
        if sr != 16000:
            raise ValueError(f"Expected 16kHz, got {sr} for {p}")
        pcm = np.ascontiguousarray(data.mean(axis=1), dtype="<f4")
        payload = struct.pack("<I", len(pcm)) + pcm.tobytes()
        clips.append((row.get("id", p.stem), payload, len(pcm) / 16000.0, row["text"]))
    return clips


def run_once(
    bin_path: str,
    model: str,
    vad: str,
    lang: str,
    beam: int,
    threads: int,
    clips: list[tuple[str, bytes, float, str]],
    extra_args: list[str] | None = None,
) -> tuple[float, float, list[str], int]:
    cmd = [bin_path, model, vad, lang, str(beam), str(threads)] + (extra_args or [])
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None and proc.stdout is not None
    # Warmup / model load happens before first read; time only transcription loop
    # Also measure Rust internal elapsed_s sum AND wall time across all clips
    rust_elapsed = 0.0
    hyps: list[str] = []
    errors = 0
    t_wall0 = time.perf_counter()
    for _cid, payload, _dur, _ref in clips:
        proc.stdin.write(payload)
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            errors += 1
            hyps.append("")
            continue
        rec = json.loads(line.decode("utf-8"))
        rust_elapsed += float(rec["elapsed_s"])
        hyps.append(rec["text"])
    t_wall = time.perf_counter() - t_wall0
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        raise RuntimeError(f"{bin_path} exited with {rc}: {err}")
    return rust_elapsed, t_wall, hyps, errors


def calc_wer(refs: list[str], hyps: list[str]) -> float:
    rn = [normalize_for_eval(r) for r in refs]
    hn = [normalize_for_eval(h) for h in hyps]
    pairs = [(r, h) for r, h in zip(rn, hn) if r]
    if not pairs:
        return 0.0
    return 100.0 * jiwer.wer([p[0] for p in pairs], [p[1] for p in pairs])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="Baseline binary path")
    ap.add_argument("--b", required=True, help="Candidate binary path")
    ap.add_argument("--label-a", default="baseline")
    ap.add_argument("--label-b", default="candidate")
    ap.add_argument("--model", default="/tmp/taktak-ps.tzf")
    ap.add_argument("--vad", default="../../upstream/tinyasr/models/silero_vad.onnx")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--limit", type=int, default=100)
    ap.add_argument("--lang", default="ps")
    ap.add_argument("--beam", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--extra-a", default="")
    ap.add_argument("--extra-b", default="")
    args = ap.parse_args()

    clips = load_clips(Path(args.manifest), args.limit)
    total_audio = sum(c[2] for c in clips)
    refs = [c[3] for c in clips]
    extra_a = args.extra_a.split() if args.extra_a else []
    extra_b = args.extra_b.split() if args.extra_b else []

    print(f"Loaded {len(clips)} clips ({total_audio:.1f}s = {total_audio/60:.2f} min) | beam={args.beam} threads={args.threads} runs={args.runs}")
    print(f"Load avg: {os.getloadavg()}")

    times_a, times_b = [], []
    hyps_a_ref, hyps_b_ref = None, None
    for r in range(args.runs):
        # Alternate order each iteration to cancel drift
        order = [("A", args.a, extra_a), ("B", args.b, extra_b)] if r % 2 == 0 else [("B", args.b, extra_b), ("A", args.a, extra_a)]
        for tag, bpath, ex in order:
            rust_s, wall_s, hyps, errs = run_once(bpath, args.model, args.vad, args.lang, args.beam, args.threads, clips, ex)
            assert errs == 0, f"Errors={errs} in {tag}"
            xrt = total_audio / rust_s
            print(f"  run {r+1}/{args.runs} [{tag}] rust={rust_s:.3f}s ({xrt:6.2f}x RT) wall={wall_s:.3f}s")
            if tag == "A":
                times_a.append(rust_s)
                if hyps_a_ref is None:
                    hyps_a_ref = hyps
            else:
                times_b.append(rust_s)
                if hyps_b_ref is None:
                    hyps_b_ref = hyps

    assert hyps_a_ref is not None and hyps_b_ref is not None
    med_a, lo_a, hi_a = statistics.median(times_a), min(times_a), max(times_a)
    med_b, lo_b, hi_b = statistics.median(times_b), min(times_b), max(times_b)
    wer_a = calc_wer(refs, hyps_a_ref)
    wer_b = calc_wer(refs, hyps_b_ref)
    exact_match = sum(1 for a, b in zip(hyps_a_ref, hyps_b_ref) if a == b)
    speedup = med_a / med_b

    print("\n=== SUMMARY ===")
    print(f"  {args.label_a:16s}: median={med_a:.3f}s [{lo_a:.3f}..{hi_a:.3f}s]  => {total_audio/med_a:6.2f}x RT [{total_audio/hi_a:.2f}..{total_audio/lo_a:.2f}x]  NormWER={wer_a:.2f}%")
    print(f"  {args.label_b:16s}: median={med_b:.3f}s [{lo_b:.3f}..{hi_b:.3f}s]  => {total_audio/med_b:6.2f}x RT [{total_audio/hi_b:.2f}..{total_audio/lo_b:.2f}x]  NormWER={wer_b:.2f}%")
    print(f"  Speedup (B/A)   : {speedup:.3f}x ({(speedup-1)*100:+.1f}%) | exact transcript match: {exact_match}/{len(clips)} | dWER={wer_b-wer_a:+.2f} pts")


if __name__ == "__main__":
    main()
