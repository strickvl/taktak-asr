# Training recipe and engineering notes

## Why naive cross-lingual fine-tuning fails

Warm-starting Pashto from Telegram's float32 Persian (`fa`) Zapformer checkpoint transfers 567 of 574 tensors (dropping only the 7 vocabulary-dependent embedding and output projection tensors).

If you unfreeze the Persian encoder on step 1 while those 7 Pashto output tensors are random noise, the noisy gradients destroy the pretrained acoustic encoder within the first 500 steps:
- Effective rank of the 512-dim encoder output collapsed from **125.9** (Persian init) down to **7.3** under AdamW (`lr_enc=4e-4`) and **2.5** under ScaledAdam (`2.3e-2`).
- Swapped-audio TDT loss discrimination collapsed from **+0.774** (frozen probe) down to **+0.005** — the model stopped listening to audio and memorized dataset-level phrases, plateauing around `0.71–0.83` pruned validation loss.

Freezing all 552 encoder parameters for 1,000 head-alignment steps first (`lr_head=3e-3`) lets the new Pashto heads lock onto the Persian acoustic features (`VALID` loss drops `3.71 → 0.344`), after which gentle unfreezing (`lr_enc=1.2e-4`) converges cleanly without collapse.

## Pashto v1 (72.75h, ~31 min on 2× RTX 4090)

Script: `scripts/run_pashto_v3.sh`.
- **Corpus:** 40,685 clips (72.75h) from Common Voice 22 `other` (30.87h), Meta Omnilingual `pbt`/`pbu`/`pst` (17.82h), Common Voice 20 (9.43h), FLEURS `ps_af` (8.18h), and Common Voice 22 `train` (6.45h).
- **Tokenizer (`data/tok_v2`):** 1,024-piece Pashto BPE SentencePiece (0 unknowns across 920,365 training tokens; 0.09% `<unk>` rate on CV26/CV28).
- **Stages:** 1,000 frozen-encoder steps (`lr_head=3e-3`) → 4,000 unfrozen steps (`lr_enc=1.2e-4`, `lr_head=4e-4`, `model.use_zapformer=True`, `zap_aux_loss_scale=0.05`, SpecAugment) → 3-checkpoint soup → 600 INT4 QAT steps (`lr=5e-5`).

## Pashto v2 (297.42h, ~50 min on 2× RTX 4090 — superseded by v3)

Script: `scripts/run_pashto_v4.sh`. Added 250.4h of Common Voice 26 from a Kaggle preprocessed mirror, fixed streaming `(16, 128)` alignment in `configs/zapformer_ps.json` and validation, added Lhotse `PerturbSpeed([0.95, 1.05], p=0.3)`, and implemented 1-to-1 export-matched INT4 QAT across all 166 quantized tensors. Kept private due to the Kaggle mirror's CC BY-SA tag and missing post-CV22 `client_id`s.

## TakTak v1 / Pashto v3 (351.56h, ~72 min on 2× RTX 4090 — clean public release)

Script: `scripts/run_pashto_v5.sh`. Clean-room lineage initialized directly from v1's float soup (`exp/ps_v3_s2_full/soup.pt`, 574/574 tensors — zero Kaggle CV26 mirror data).

- **Corpus (`data/cuts/mix_v5.json`, 260,222 clips, 351.56h, 100% CC0-1.0 + CC BY 4.0):**
  - 56% audio share: official Mozilla Data Collective Common Voice 28.0 (`scripts/prepare_cv28_data.py`, 250,771 clips, 298.06h, `up_votes>=2, down_votes==0`, 100% speaker-disjoint against all 5,124 CV22+CV28 dev/test speakers, capped at 800 clips/speaker across 1,606 unique speakers and 4 clips/normalized sentence).
  - 20% audio share: cleaned Meta Omnilingual `pbt`/`pbu`/`pst` (2,512 clips, 17.82h).
  - 13% audio share: cleaned Google FLEURS `ps_af` (2,345 clips, 8.17h).
  - 11% audio share: official Mozilla Data Collective Common Voice Spontaneous Speech 6.0 (`scripts/align_spontaneous_ps.py`, 4,594 cuts, 27.51h — 446 native `<=30s` clips plus 4,148 segments from 782 long-form monologues anchor-aligned with `ps_tinyasr_v1` word timestamps while retaining 100% original human CC0 transcripts).
- **Stage 1 (12,000 float steps):** `lr_enc=9e-5`, `lr_head=2.8e-4`, `warmup=400`, `weight_decay=0.01`, SpecAugment + `PerturbSpeed([0.95, 1.05], p=0.3)`, fixed `(16, 128)` streaming validation. `VALID(16,128)` dropped `0.1816 → 0.1571`. Top-4 checkpoints (`5000`, `6000`, `8000`, plus best neighbor) averaged via `scripts/select_top_checkpoints.py`.
- **Stage 2 (1,000 export-matched INT4 QAT steps):** Frozen decoder/joiner, `lr=4e-5`, 1-to-1 fake quantization across all 166 exported tensors. `VALID(16,128)` improved to **`0.1559`**, exported deterministically (`mtime=0`) to `models/taktak-ps.tzf.gz` (`34.15 MiB`, `sha256: aef2090245b03486599f34aa9f9177ba217b4c1504e645b707dab74cf4dcdef7`).

## Dari (`prs`) zero-shot baseline

Telegram's shipped Persian model (`fa.tzf`, 34 MiB) scored **11.88% Norm WER / 3.16% Norm CER** zero-shot on 40 test clips from `latif98/whisper-dari-16k` on CPU. Inspected clips in that dataset lean toward formal/Iranian-register Persian rather than colloquial Kabuli or Herati Dari, so evaluation on genuine Afghan Dari speech is still needed before deciding whether Dari warrants a dedicated fine-tune.

## Repository layout

- `configs/zapformer_ps.json` — Zapformer v10 c6 streaming config for Pashto (1,024 BPE).
- `scripts/normalize_pashto.py` — Pashto text cleaning and strict/normalized WER/CER helpers.
- `scripts/prepare_pashto_data.py`, `scripts/add_extra_pashto_data.py`, `scripts/prepare_cv26_data.py`, `scripts/prepare_cv28_data.py`, `scripts/align_spontaneous_ps.py` — dataset ingestion, speaker/sentence filtering, spontaneous monologue alignment, and duration-balanced mixtures.
- `scripts/make_encoder_init.py` — extracts vocab-independent warm-start tensors from Persian `fa`.
- `scripts/train_pashto_adamw.py`, `scripts/run_pashto_v3.sh`, `scripts/run_pashto_v4.sh`, `scripts/run_pashto_v5.sh` — dual-GPU DDP training, `(16,128)` streaming validation, and export-matched INT4 QAT pipelines.
- `scripts/average_checkpoints.py`, `scripts/select_top_checkpoints.py` — validation-ranked checkpoint soup averaging.
- `scripts/export_zapformer.py` — QAT-aware deterministic `.tzf.gz` exporter.
- `scripts/eval_tzf.py`, `scripts/benchmark_baselines.py`, `scripts/make_charts.py` — Rust CPU evaluator, Hugging Face baseline runner, and chart generator.
- `scripts/transcribe.py` — offline local audio file transcription CLI (defaults to `models/taktak-ps.tzf.gz`).
- `tools/tinyasr-eval/` — zero-dependency Rust CLI wrapping `tinyasr::Transcription` (with optional word-timestamp JSON output).
- `results/` — saved JSON evaluation summaries for v1, v2, v3, QAT ablations, and all 9 baseline contenders.
