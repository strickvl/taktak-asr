#!/usr/bin/env python3
"""Select top-K saved checkpoints by validation loss from valid_history.json and average them into a soup."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import average_checkpoints


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exp_dir", type=Path)
    p.add_argument("out_ckpt", type=Path)
    p.add_argument("--top-k", type=int, default=3)
    p.add_argument("--min-step", type=int, default=1000)
    args = p.parse_args()

    hist = json.loads((args.exp_dir / "valid_history.json").read_text())
    eligible = []
    for row in hist:
        step = int(row["step"])
        if step < args.min_step:
            continue
        ckpt = args.exp_dir / f"checkpoint-{step}.pt"
        if ckpt.exists():
            eligible.append((float(row["loss"]), step, ckpt))
    eligible.sort(key=lambda x: x[0])
    chosen = eligible[: args.top_k]
    if not chosen:
        raise RuntimeError(f"No eligible checkpoints found in {args.exp_dir}")
    print(f"[soup] Selected top-{len(chosen)} checkpoints by VALID(16,128) loss:", flush=True)
    for loss, step, ckpt in chosen:
        print(f"  step={step:5d} loss={loss:.4f} -> {ckpt}", flush=True)

    sys.argv = ["average_checkpoints.py"] + [str(c[2]) for c in chosen] + ["--output", str(args.out_ckpt), "--step", str(chosen[0][1])]
    average_checkpoints.main()


if __name__ == "__main__":
    main()
