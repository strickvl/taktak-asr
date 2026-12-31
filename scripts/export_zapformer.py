#!/usr/bin/env python3
"""Wrapper around upstream export_tzf_zapformer.py that unwraps QAT parametrizations and exports deterministic .tzf.gz."""
from __future__ import annotations

import argparse
import gzip
import os
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "upstream/tinyasr/train"
SUPPORT_DIR = TRAIN_DIR / "support"
sys.path.insert(0, str(SUPPORT_DIR))
sys.path.insert(0, str(TRAIN_DIR))

import model_io


def _load_model_state(path: str) -> dict[str, torch.Tensor]:
    p = Path(path)
    if p.suffix == ".safetensors":
        sd = load_file(str(p), device="cpu")
    else:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        sd = ckpt.get("model_avg") or ckpt.get("model") or ckpt if isinstance(ckpt, dict) else ckpt
    clean = {}
    for k, v in sd.items():
        if not isinstance(v, torch.Tensor):
            continue
        if ".parametrizations." in k:
            if not k.endswith(".parametrizations.weight.original"):
                continue
            k = k.replace(".parametrizations.weight.original", ".weight")
        k = k.replace("._orig_mod.", ".")
        if k.startswith("module."):
            k = k[len("module."):]
        clean[k] = v
    return clean


model_io.load_model_state = _load_model_state  # type: ignore[attr-defined]
import export_tzf_zapformer  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ckpt", type=Path)
    p.add_argument("tok_dir", type=Path)
    p.add_argument("out_tzf_gz", type=Path)
    p.add_argument("--langs", default="ps")
    p.add_argument("--int4", action=argparse.BooleanOptionalAction, default=True)
    args = p.parse_args()

    out_gz = args.out_tzf_gz
    assert out_gz.name.endswith(".tzf.gz"), "Output must end in .tzf.gz"
    out_raw = out_gz.with_suffix("")
    out_raw.parent.mkdir(parents=True, exist_ok=True)
    out_raw.unlink(missing_ok=True)
    out_gz.unlink(missing_ok=True)

    langs = [x.strip() for x in args.langs.split(",") if x.strip()]
    os.environ["V5_LANGS"] = args.langs
    export_tzf_zapformer.export_zap(
        str(args.ckpt),
        str(args.tok_dir),
        str(out_raw),
        langs=langs,
        use_int8=not args.int4,
        use_int4=args.int4,
    )
    with out_raw.open("rb") as src, out_gz.open("wb") as raw_dst:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_dst, compresslevel=9, mtime=0) as dst:
            dst.write(src.read())
    out_raw.unlink()
    sz = out_gz.stat().st_size / (1024 * 1024)
    print(f"Exported {out_gz} ({sz:.2f} MiB, int4={args.int4})")


if __name__ == "__main__":
    main()
