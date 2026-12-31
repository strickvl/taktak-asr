#!/usr/bin/env python3
"""Extract vocab-independent weights from a TinyASR float32 checkpoint for cross-lingual warm start."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch
from safetensors.torch import load_file

VOCAB_INDEXED_PREFIXES = (
    "decoder.embedding.",
    "joiner.output_linear.",
    "simple_am_proj.",
    "simple_lm_proj.",
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src", type=Path, required=True, help="Source .safetensors or .pt checkpoint")
    p.add_argument("--dst", type=Path, required=True, help="Output warm-start .pt file")
    args = p.parse_args()

    if args.src.suffix == ".safetensors":
        state = load_file(str(args.src), device="cpu")
    else:
        raw = torch.load(args.src, map_location="cpu", weights_only=True)
        state = raw.get("model", raw)

    keep = {k: v for k, v in state.items() if not k.startswith(VOCAB_INDEXED_PREFIXES)}
    dropped = sorted(k for k in state if k not in keep)
    args.dst.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": keep}, args.dst)
    print(f"Saved {len(keep)}/{len(state)} vocab-independent tensors to {args.dst}")
    print(f"Dropped vocab-indexed tensors ({len(dropped)}): {dropped}")


if __name__ == "__main__":
    main()
