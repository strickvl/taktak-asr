#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

export OMP_NUM_THREADS=1
export NCCL_NVLS_ENABLE=0
export PYTORCH_ALLOC_CONF=expandable_segments:True

TORCHRUN=".venv/bin/torchrun --nproc_per_node=2 --master_port=29531"
PYTHON=".venv/bin/python"
COMMON="--config configs/zapformer_ps.json --tok-dir data/tok_v2 --mix data/cuts/mix_v4.json --valid data/cuts/clean_valid.jsonl.gz --langs ps"

echo "=== Stage 1: Float fine-tune from v1 soup on expanded CV26+Omni+FLEURS corpus (8,000 steps) ==="
$TORCHRUN scripts/train_pashto_adamw.py $COMMON \
  --init exp/ps_v3_s2_full/soup.pt \
  --strict-init \
  --exp-dir exp/ps_v4_full \
  --steps 8000 --warmup 300 \
  --lr-enc 8e-5 --lr-head 2.5e-4 \
  --weight-decay 0.01 \
  --max-duration 350 --num-workers 8 \
  --valid-every 500 --save-every 500 --log-every 100 \
  --speed-perturb --seed 102

echo "=== Stage 1.5: Top-3 checkpoint soup (by VALID(16,128) loss) + pre-QAT export ==="
$PYTHON scripts/select_top_checkpoints.py exp/ps_v4_full exp/ps_v4_full/soup.pt --top-k 3 --min-step 2000
$PYTHON scripts/export_zapformer.py exp/ps_v4_full/soup.pt data/tok_v2 models/ps_v4_preqat.tzf.gz --langs ps --int4

echo "=== Stage 2: Export-matched INT4 QAT (800 steps, frozen dec/join) ==="
$TORCHRUN scripts/train_pashto_adamw.py $COMMON \
  --init exp/ps_v4_full/soup.pt \
  --strict-init \
  --exp-dir exp/ps_v4_qat \
  --steps 800 --warmup 50 \
  --lr-enc 4e-5 --lr-head 4e-5 \
  --weight-decay 0.01 \
  --max-duration 350 --num-workers 8 \
  --valid-every 200 --save-every 200 --log-every 50 \
  --qat --freeze-dec-join --seed 202

echo "=== Stage 2.5: Export final INT4 Pashto v2 .tzf.gz ==="
$PYTHON scripts/export_zapformer.py exp/ps_v4_qat/best.pt data/tok_v2 models/ps_tinyasr_v2.tzf.gz --langs ps --int4
echo "=== DONE: models/ps_tinyasr_v2.tzf.gz ==="
ls -lh models/ps_v4_preqat.tzf.gz models/ps_tinyasr_v2.tzf.gz
