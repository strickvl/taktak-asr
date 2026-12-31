#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
PY="$ROOT/.venv/bin/python"
TORCHRUN="$ROOT/.venv/bin/torchrun"
export PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1
export NCCL_NVLS_ENABLE=0

S1_STEPS=${S1_STEPS:-1000}
S2_STEPS=${S2_STEPS:-4000}
QAT_STEPS=${QAT_STEPS:-600}

echo "=== Stage 1: Frozen Persian Encoder Head Alignment ($S1_STEPS steps on 2x 4090) ==="
"$TORCHRUN" --nproc_per_node=2 --master_port=29521 "$ROOT/scripts/train_pashto_adamw.py" \
  --config "$ROOT/configs/zapformer_ps.json" \
  --init "$ROOT/data/init/fa_warmstart.pt" \
  --tok-dir "$ROOT/data/tok_v2" \
  --mix "$ROOT/data/cuts/mix_v3.json" \
  --valid "$ROOT/data/cuts/valid.jsonl.gz" \
  --exp-dir "$ROOT/exp/ps_v3_s1_frozen" \
  --langs ps --steps "$S1_STEPS" --warmup 80 \
  --lr-enc 0 --lr-head 3e-3 --max-duration 400 \
  --valid-every 250 --save-every 500 --log-every 100 \
  --freeze-encoder --no-spec-aug

echo "=== Stage 2: Full Unfrozen Gentle Fine-Tuning ($S2_STEPS steps on 2x 4090) ==="
"$TORCHRUN" --nproc_per_node=2 --master_port=29522 "$ROOT/scripts/train_pashto_adamw.py" \
  --config "$ROOT/configs/zapformer_ps.json" \
  --init "$ROOT/exp/ps_v3_s1_frozen/best.pt" \
  --tok-dir "$ROOT/data/tok_v2" \
  --mix "$ROOT/data/cuts/mix_v3.json" \
  --valid "$ROOT/data/cuts/valid.jsonl.gz" \
  --exp-dir "$ROOT/exp/ps_v3_s2_full" \
  --langs ps --steps "$S2_STEPS" --warmup 200 \
  --lr-enc 1.2e-4 --lr-head 4e-4 --max-duration 350 \
  --valid-every 500 --save-every 500 --log-every 100

echo "=== Stage 2.5: Checkpoint Soup (best 3 late checkpoints) + Pre-QAT Export ==="
"$PY" "$ROOT/scripts/average_checkpoints.py" \
  "$ROOT/exp/ps_v3_s2_full/checkpoint-$((S2_STEPS - 1000)).pt" \
  "$ROOT/exp/ps_v3_s2_full/checkpoint-$((S2_STEPS - 500)).pt" \
  "$ROOT/exp/ps_v3_s2_full/checkpoint-$S2_STEPS.pt" \
  --output "$ROOT/exp/ps_v3_s2_full/soup.pt" --step "$S2_STEPS"

"$PY" "$ROOT/scripts/export_zapformer.py" \
  "$ROOT/exp/ps_v3_s2_full/soup.pt" "$ROOT/data/tok_v2" \
  "$ROOT/models/ps_v3_preqat.tzf.gz" --langs ps --int4

echo "=== Stage 3: INT4 QAT ($QAT_STEPS steps, frozen dec/join) + Final Export ==="
"$TORCHRUN" --nproc_per_node=2 --master_port=29523 "$ROOT/scripts/train_pashto_adamw.py" \
  --config "$ROOT/configs/zapformer_ps.json" \
  --init "$ROOT/exp/ps_v3_s2_full/soup.pt" \
  --tok-dir "$ROOT/data/tok_v2" \
  --mix "$ROOT/data/cuts/mix_v3.json" \
  --valid "$ROOT/data/cuts/valid.jsonl.gz" \
  --exp-dir "$ROOT/exp/ps_v3_s3_qat" \
  --langs ps --steps "$QAT_STEPS" --warmup 50 \
  --lr-enc 5e-5 --lr-head 5e-5 --max-duration 350 \
  --valid-every 200 --save-every 300 --log-every 100 \
  --qat --freeze-dec-join

"$PY" "$ROOT/scripts/export_zapformer.py" \
  "$ROOT/exp/ps_v3_s3_qat/best.pt" "$ROOT/data/tok_v2" \
  "$ROOT/models/ps_tinyasr_v1.tzf.gz" --langs ps --int4

ls -lh "$ROOT/models/ps_v3_preqat.tzf.gz" "$ROOT/models/ps_tinyasr_v1.tzf.gz"
