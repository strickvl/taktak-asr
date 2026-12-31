#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=1
export NCCL_NVLS_ENABLE=0
export PYTORCH_ALLOC_CONF=expandable_segments:True

TORCHRUN=".venv/bin/torchrun --nproc_per_node=2 --master_port=29541"
PYTHON=".venv/bin/python"
COMMON="--config configs/zapformer_ps.json --tok-dir data/tok_v2 --mix data/cuts/mix_v5.json --valid data/cuts/clean_valid.jsonl.gz --langs ps"

echo "=== Stage 1: Clean-room v3 float fine-tune from v1 soup (100% Apache-2.0/CC0/CC-BY-4.0, 14,000 steps) ==="
$TORCHRUN scripts/train_pashto_adamw.py $COMMON \
  --init exp/ps_v3_s2_full/soup.pt \
  --strict-init \
  --exp-dir exp/ps_v5_full \
  --steps 12000 --warmup 400 \
  --lr-enc 9e-5 --lr-head 2.8e-4 \
  --weight-decay 0.01 \
  --max-duration 350 --num-workers 8 \
  --valid-every 1000 --save-every 1000 --log-every 200 \
  --speed-perturb --seed 303

echo "=== Stage 1.5: Top-4 checkpoint soup (by VALID(16,128) loss) + pre-QAT export ==="
$PYTHON scripts/select_top_checkpoints.py exp/ps_v5_full exp/ps_v5_full/soup.pt --top-k 4 --min-step 4000
$PYTHON scripts/export_zapformer.py exp/ps_v5_full/soup.pt data/tok_v2 models/ps_v5_preqat.tzf.gz --langs ps --int4

echo "=== Stage 2: Export-matched INT4 QAT (1,000 steps, frozen dec/join) ==="
$TORCHRUN scripts/train_pashto_adamw.py $COMMON \
  --init exp/ps_v5_full/soup.pt \
  --strict-init \
  --exp-dir exp/ps_v5_qat \
  --steps 1000 --warmup 60 \
  --lr-enc 4e-5 --lr-head 4e-5 \
  --weight-decay 0.01 \
  --max-duration 350 --num-workers 8 \
  --valid-every 200 --save-every 200 --log-every 50 \
  --qat --freeze-dec-join --seed 404

echo "=== Stage 2.5: Export final clean-license INT4 Pashto v3 .tzf.gz ==="
$PYTHON scripts/export_zapformer.py exp/ps_v5_qat/best.pt data/tok_v2 models/ps_tinyasr_v3.tzf.gz --langs ps --int4
echo "=== DONE: models/ps_tinyasr_v3.tzf.gz ==="
ls -lh models/ps_v5_preqat.tzf.gz models/ps_tinyasr_v3.tzf.gz
