#!/usr/bin/env python3
"""Transcribe one or more local audio files completely offline on CPU using tinyasr-eval."""
from __future__ import annotations

import argparse
import gzip
import json
import os
import shutil
import struct
import subprocess
import tempfile
import zlib
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

try:
    import av
    import numpy as np
except ImportError as exc:
    DEPENDENCY_ERROR = str(exc)
else:
    DEPENDENCY_ERROR = None

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "models/taktak-ps.tzf.gz"
DEFAULT_BIN = ROOT / "tools/tinyasr-eval/target/release/tinyasr-eval"
DEFAULT_VAD = ROOT / "upstream/tinyasr/models/silero_vad.onnx"
SETUP = "Run bash scripts/setup.sh from the TakTak directory."


def load_pcm_16k_mono(path: Path) -> np.ndarray:
    chunks: list[np.ndarray] = []
    # A local playlist can point to remote media. Only allow file reads.
    with av.open(str(path.absolute()), options={"protocol_whitelist": "file"}) as container:
        if not container.streams.audio:
            raise ValueError("This file has no audio stream.")
        resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
        for frame in container.decode(audio=0):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):
            chunks.append(out.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype="<f4")
    return np.ascontiguousarray(np.concatenate(chunks), dtype="<f4")


@contextmanager
def unpacked_model(path: Path) -> Iterator[Path]:
    if path.suffix != ".gz":
        yield path
        return
    with tempfile.TemporaryDirectory() as work:
        model = Path(work) / "model.tzf"
        try:
            with gzip.open(path, "rb") as src, model.open("wb") as dst:
                shutil.copyfileobj(src, dst)
        except (OSError, EOFError, zlib.error) as exc:
            raise SystemExit(f"Cannot unpack speech model {path}. {exc}") from exc
        yield model


def transcribe(args: argparse.Namespace, model: Path) -> None:
    command = [str(args.bin.absolute()), str(model), str(args.vad), args.lang, str(args.beam), str(args.threads)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        assert proc.stdin is not None and proc.stdout is not None
        for audio_path in args.audio:
            try:
                pcm = load_pcm_16k_mono(audio_path)
            except (av.error.FFmpegError, OSError, ValueError) as exc:
                raise SystemExit(f"Cannot read audio from {audio_path}. {exc}") from exc
            proc.stdin.write(struct.pack("<I", len(pcm)))
            proc.stdin.write(pcm.tobytes())
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise SystemExit(f"The decoder stopped before returning a transcript for {audio_path}.")
            try:
                result = json.loads(line)
                speed = result["audio_s"] / max(result["elapsed_s"], 1e-6)
                if not isinstance(result["text"], str):
                    raise TypeError
            except (ValueError, KeyError, TypeError) as exc:
                raise SystemExit(f"Invalid decoder response for {audio_path}. Check --bin.") from exc
            print(f"=== {audio_path} ({result['audio_s']:.1f}s, {speed:.1f}x RT) ===")
            print(result["text"])
    if proc.returncode:
        raise SystemExit(f"The decoder exited with status {proc.returncode}.")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("audio", type=Path, nargs="+", help="Local audio file(s) (.wav, .flac, .mp3, .m4a, .ogg, ...)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--lang", default="ps")
    p.add_argument("--beam", type=int, default=4)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--bin", default=str(DEFAULT_BIN))
    p.add_argument("--vad", type=Path, default=DEFAULT_VAD)
    args = p.parse_args()

    if DEPENDENCY_ERROR:
        raise SystemExit(f"Missing Python dependencies. {DEPENDENCY_ERROR}. {SETUP} Use .venv/bin/python.")
    if not os.path.dirname(args.bin):
        executable = shutil.which(args.bin)
        if not executable:
            raise SystemExit(f"Missing decoder {args.bin} on PATH. Check --bin. {SETUP}")
        args.bin = executable
    args.bin = Path(args.bin)
    for label, path in (("speech model", args.model), ("decoder", args.bin), ("voice detector", args.vad)):
        if not path.is_file():
            raise SystemExit(f"Missing {label} at {path}. Check the path. {SETUP}")
    if not os.access(args.bin, os.X_OK):
        raise SystemExit(f"Cannot execute the decoder at {args.bin}. Check its permissions. {SETUP}")
    for path in args.audio:
        if not path.is_file():
            raise SystemExit(f"Missing audio file at {path}. Check the recording path.")

    try:
        with unpacked_model(args.model) as model:
            transcribe(args, model)
    except BrokenPipeError as exc:
        raise SystemExit("The decoder stopped while reading audio. Check the decoder and model files.") from exc
    except OSError as exc:
        raise SystemExit(f"Cannot run TakTak. {exc}") from exc


if __name__ == "__main__":
    main()
