#!/usr/bin/env python3
"""Evaluate an exported .tzf/.tzf.gz TinyASR model on one or more JSONL benchmarks using the Rust CPU runtime."""
from __future__ import annotations

import argparse
import gzip
import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import jiwer
import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))
from normalize_pashto import normalize_for_eval

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_BIN = ROOT / "tools/tinyasr-eval/target/release/tinyasr-eval"
DEFAULT_VAD = ROOT / "upstream/tinyasr/models/silero_vad.onnx"


def load_pcm_f32(path: Path) -> np.ndarray:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != 16000:
        raise ValueError(f"Expected 16 kHz audio, got {sr} for {path}")
    return np.ascontiguousarray(data.mean(axis=1), dtype="<f4")


def eval_manifest(
    proc: subprocess.Popen,
    manifest: Path,
    *,
    limit: int = 0,
    show_samples: int = 3,
) -> dict:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        rows = rows[:limit]

    refs_norm, hyps_norm = [], []
    refs_strict, hyps_strict = [], []
    total_audio = 0.0
    total_elapsed = 0.0
    samples = []

    assert proc.stdin is not None and proc.stdout is not None
    for row in rows:
        audio_path = (manifest.resolve().parent / row["audio"]).resolve()
        pcm = load_pcm_f32(audio_path)
        proc.stdin.write(struct.pack("<I", len(pcm)))
        proc.stdin.write(pcm.tobytes())
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("tinyasr-eval exited prematurely")
        res = json.loads(line)
        hyp = res["text"]
        ref = row["text"]
        total_audio += float(res["audio_s"])
        total_elapsed += float(res["elapsed_s"])

        rn = normalize_for_eval(ref, strict=False)
        hn = normalize_for_eval(hyp, strict=False)
        rs = normalize_for_eval(ref, strict=True)
        hs = normalize_for_eval(hyp, strict=True)
        if rn:
            refs_norm.append(rn)
            hyps_norm.append(hn)
        if rs:
            refs_strict.append(rs)
            hyps_strict.append(hs)
        if len(samples) < show_samples:
            samples.append((row.get("id", ""), ref, hyp))

    norm_wer = 100.0 * jiwer.wer(refs_norm, hyps_norm)
    norm_cer = 100.0 * jiwer.cer(refs_norm, hyps_norm)
    strict_wer = 100.0 * jiwer.wer(refs_strict, hyps_strict)
    strict_cer = 100.0 * jiwer.cer(refs_strict, hyps_strict)
    speed = total_audio / max(total_elapsed, 1e-6)
    return {
        "name": manifest.stem,
        "n": len(rows),
        "audio_s": total_audio,
        "elapsed_s": total_elapsed,
        "norm_wer": norm_wer,
        "norm_cer": norm_cer,
        "strict_wer": strict_wer,
        "strict_cer": strict_cer,
        "speed_x": speed,
        "samples": samples,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True, help="Path to .tzf or .tzf.gz")
    p.add_argument("--lang", default="ps")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int, default=0, help="Optional cap per manifest for quick smoke checks")
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--vad", type=Path, default=DEFAULT_VAD)
    p.add_argument("--out-json", type=Path, default=None)
    p.add_argument("manifests", type=Path, nargs="+")
    args = p.parse_args()

    model_size_mib = args.model.stat().st_size / (1024 * 1024)
    tmp_ctx = None
    tzf_path = args.model
    if args.model.suffix == ".gz":
        tmp_ctx = tempfile.NamedTemporaryFile(suffix=".tzf", delete=False)
        with gzip.open(args.model, "rb") as src:
            tmp_ctx.write(src.read())
        tmp_ctx.close()
        tzf_path = Path(tmp_ctx.name)

    try:
        proc = subprocess.Popen(
            [str(args.bin), str(tzf_path), str(args.vad), args.lang, str(args.beam), str(args.threads)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=False,
        )
        results = []
        for m in args.manifests:
            r = eval_manifest(proc, m, limit=args.limit)
            results.append(r)
            print(
                f"[{r['name']:16}] n={r['n']:4d} | Norm WER={r['norm_wer']:5.2f}% | "
                f"Norm CER={r['norm_cer']:5.2f}% | Strict WER={r['strict_wer']:5.2f}% | "
                f"speed={r['speed_x']:5.1f}x realtime",
                flush=True,
            )
        if proc.stdin:
            proc.stdin.close()
        proc.wait()

        avg_nwer = sum(r['norm_wer'] for r in results) / len(results)
        avg_ncer = sum(r['norm_cer'] for r in results) / len(results)
        avg_swer = sum(r['strict_wer'] for r in results) / len(results)
        tot_audio = sum(r["audio_s"] for r in results)
        tot_elap = sum(r["elapsed_s"] for r in results)
        print("-" * 100)
        print(
            f"[MACRO AVG ({len(results)} bench)] n={sum(r['n'] for r in results)} | "
            f"Norm WER={avg_nwer:.2f}% | Norm CER={avg_ncer:.2f}% | Strict WER={avg_swer:.2f}% | "
            f"size={model_size_mib:.2f} MiB | speed={tot_audio/max(tot_elap,1e-6):.1f}x realtime"
        )
        for r in results:
            print(f"\n--- Samples from {r['name']} ---")
            for cid, ref, hyp in r["samples"]:
                print(f"  [{cid}] REF: {ref}")
                print(f"  [{cid}] HYP: {hyp}")
        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(json.dumps({
                "model": str(args.model),
                "size_mib": round(model_size_mib, 2),
                "lang": args.lang,
                "beam": args.beam,
                "threads": args.threads,
                "benchmarks": results,
            }, ensure_ascii=False, indent=2), encoding="utf-8")
    finally:
        if tmp_ctx is not None:
            Path(tmp_ctx.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
