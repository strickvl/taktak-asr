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
from normalize_pashto import has_digits, normalize_for_eval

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
    preds_dir: Path | None = None,
) -> dict:
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip()]
    if limit > 0:
        rows = rows[:limit]

    refs_norm, hyps_norm = [], []
    refs_strict, hyps_strict = [], []
    refs_nodigit, hyps_nodigit = [], []
    total_audio = 0.0
    total_elapsed = 0.0
    samples = []
    all_preds = []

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
        res = json.loads(line.decode("utf-8"))
        hyp = res["text"]
        ref = row["text"]
        audio_s = float(res["audio_s"])
        elapsed_s = float(res["elapsed_s"])
        total_audio += audio_s
        total_elapsed += elapsed_s

        rn = normalize_for_eval(ref, strict=False)
        hn = normalize_for_eval(hyp, strict=False)
        rs = normalize_for_eval(ref, strict=True)
        hs = normalize_for_eval(hyp, strict=True)
        if rn:
            refs_norm.append(rn)
            hyps_norm.append(hn)
            if not has_digits(ref):
                refs_nodigit.append(rn)
                hyps_nodigit.append(hn)
        if rs:
            refs_strict.append(rs)
            hyps_strict.append(hs)
        if len(samples) < show_samples:
            samples.append((row.get("id", ""), ref, hyp))
        if preds_dir is not None:
            all_preds.append({
                "id": row.get("id", ""),
                "audio": row["audio"],
                "ref": ref,
                "hyp": hyp,
                "audio_s": round(audio_s, 3),
                "elapsed_s": round(elapsed_s, 5),
            })

    if preds_dir is not None:
        preds_dir.mkdir(parents=True, exist_ok=True)
        pf = preds_dir / f"{manifest.stem}.preds.jsonl"
        with pf.open("w", encoding="utf-8") as f:
            for item in all_preds:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    norm_wer = 100.0 * jiwer.wer(refs_norm, hyps_norm)
    norm_cer = 100.0 * jiwer.cer(refs_norm, hyps_norm)
    strict_wer = 100.0 * jiwer.wer(refs_strict, hyps_strict)
    strict_cer = 100.0 * jiwer.cer(refs_strict, hyps_strict)
    nodigit_wer = 100.0 * jiwer.wer(refs_nodigit, hyps_nodigit) if refs_nodigit else norm_wer
    nodigit_cer = 100.0 * jiwer.cer(refs_nodigit, hyps_nodigit) if refs_nodigit else norm_cer
    speed = total_audio / max(total_elapsed, 1e-6)
    return {
        "name": manifest.stem,
        "n": len(rows),
        "n_nodigit": len(refs_nodigit),
        "audio_s": total_audio,
        "elapsed_s": total_elapsed,
        "norm_wer": norm_wer,
        "norm_cer": norm_cer,
        "nodigit_norm_wer": nodigit_wer,
        "nodigit_norm_cer": nodigit_cer,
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
    p.add_argument("--preds-dir", type=Path, default=None, help="Directory to save per-clip hypothesis JSONL files")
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
            r = eval_manifest(proc, m, limit=args.limit, preds_dir=args.preds_dir)
            results.append(r)
            nd_str = f" (no-digit={r['nodigit_norm_wer']:5.2f}%)" if r["n_nodigit"] < r["n"] else ""
            print(
                f"[{r['name']:18s}] n={r['n']:4d} | Norm WER={r['norm_wer']:5.2f}%{nd_str} | "
                f"Norm CER={r['norm_cer']:5.2f}% | Strict WER={r['strict_wer']:5.2f}% | "
                f"speed={r['speed_x']:5.1f}x realtime",
                flush=True,
            )
        assert proc.stdin is not None
        proc.stdin.close()
        proc.wait()

        total_n = sum(r["n"] for r in results)
        macro_wer = sum(r["norm_wer"] for r in results) / len(results)
        macro_cer = sum(r["norm_cer"] for r in results) / len(results)
        macro_swer = sum(r["strict_wer"] for r in results) / len(results)
        total_audio = sum(r["audio_s"] for r in results)
        total_elapsed = sum(r["elapsed_s"] for r in results)
        avg_speed = total_audio / max(total_elapsed, 1e-6)
        print("-" * 108)
        print(
            f"[MACRO AVG ({len(results)} bench)] n={total_n} | Norm WER={macro_wer:.2f}% | "
            f"Norm CER={macro_cer:.2f}% | Strict WER={macro_swer:.2f}% | "
            f"size={model_size_mib:.2f} MiB | speed={avg_speed:.1f}x realtime"
        )
        for r in results:
            print(f"\n--- Samples from {r['name']} ---")
            for uid, ref, hyp in r["samples"]:
                print(f"  [{uid}] REF: {ref}")
                print(f"  [{uid}] HYP: {hyp}")

        if args.out_json:
            args.out_json.parent.mkdir(parents=True, exist_ok=True)
            args.out_json.write_text(
                json.dumps(
                    {
                        "model": str(args.model),
                        "size_mib": round(model_size_mib, 2),
                        "lang": args.lang,
                        "beam": args.beam,
                        "threads": args.threads,
                        "macro_avg": {
                            "n": total_n,
                            "audio_h": round(total_audio / 3600.0, 2),
                            "norm_wer": round(macro_wer, 2),
                            "norm_cer": round(macro_cer, 2),
                            "strict_wer": round(macro_swer, 2),
                            "speed_x": round(avg_speed, 1),
                        },
                        "benchmarks": results,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
    finally:
        if tmp_ctx is not None:
            Path(tmp_ctx.name).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
