#!/usr/bin/env python3
"""Average model weights across icefall checkpoints into a pure tensor-only .pt file (weights_only=True safe)."""
from __future__ import annotations

import argparse
from pathlib import Path
import torch


def load_model_state(path: Path) -> dict[str, torch.Tensor]:
    # Checkpoints are locally produced by our own training run; allow PosixPath in icefall metadata.
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict):
        state = ckpt.get("model_avg") or ckpt.get("model") or ckpt
    else:
        raise TypeError(f"Unexpected checkpoint object in {path}: {type(ckpt)}")
    return {k: v for k, v in state.items() if isinstance(v, torch.Tensor)}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--step", type=int, default=0)
    args = p.parse_args()

    acc: dict[str, torch.Tensor] | None = None
    orig_dtypes: dict[str, torch.dtype] = {}
    for path in args.inputs:
        state = load_model_state(path)
        if acc is None:
            orig_dtypes = {k: v.dtype for k, v in state.items()}
            acc = {k: (v.float().clone() if v.is_floating_point() else v.clone()) for k, v in state.items()}
        else:
            for k, v in state.items():
                if v.is_floating_point():
                    acc[k].add_(v.float())
                else:
                    acc[k] = v.clone()
    assert acc is not None
    n = len(args.inputs)
    out_state = {}
    for k, v in acc.items():
        if v.is_floating_point():
            out_state[k] = (v / n).to(orig_dtypes[k])
        else:
            out_state[k] = v

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": out_state, "batch_idx_train": args.step}, args.output)
    print(f"Averaged {n} checkpoints ({len(out_state)} tensors) -> {args.output}")


if __name__ == "__main__":
    main()
