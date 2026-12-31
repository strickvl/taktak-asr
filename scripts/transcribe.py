#!/usr/bin/env python3
"""Transcribe one or more local audio files completely offline on CPU using tinyasr-eval."""
from __future__ import annotations

import argparse
import gzip
import json
import struct
import subprocess
import tempfile
from pathlib import Path

import av
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models/ps_tinyasr_v1.tzf.gz"
DEFAULT_BIN = ROOT / "tools/tinyasr-eval/target/release/tinyasr-eval"
DEFAULT_VAD = ROOT / "upstream/tinyasr/models/silero_vad.onnx"


def load_pcm_16k_mono(path: Path) -> np.ndarray:
    chunks: list[np.ndarray] = []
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path, nargs="+", help="Local audio file(s) (.wav, .flac, .mp3, .m4a, .ogg, ...)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--lang", default="ps")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bin", type=Path, default=DEFAULT_BIN)
    p.add_argument("--vad", type=Path, default=DEFAULT_VAD)
    args = p.parse_args()

    tmp_tzf: Path | None = None
    tzf_path = args.model
    if args.model.suffix == ".gz":
        with tempfile.NamedTemporaryFile(suffix=".tzf", delete=False) as tf:
            with gzip.open(args.model, "rb") as src:
                tf.write(src.read())
            tmp_tzf = Path(tf.name)
            tzf_path = tmp_tzf

    try:
        proc = subprocess.Popen(
            [str(args.bin), str(tzf_path), str(args.vad), args.lang, str(args.beam), str(args.threads)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=False,
        )
        assert proc.stdin is not None and proc.stdout is not None
        for audio_path in args.audio:
            pcm = load_pcm_16k_mono(audio_path)
            proc.stdin.write(struct.pack("<I", len(pcm)))
            proc.stdin.write(pcm.tobytes())
            proc.stdin.flush()
            res = json.loads(proc.stdout.readline().decode("utf-8"))
            speed = res["audio_s"] / max(res["elapsed_s"], 1e-6)
            print(f"=== {audio_path} ({res["audio_s"]:.1f}s, {speed:.1f}x RT) ===")
            print(res["text"])
        proc.stdin.close()
        proc.wait()
    finally:
        if tmp_tzf is not None:
            tmp_tzf.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
