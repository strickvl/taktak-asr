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
- **Tokenizer (`data/tok_v2`):** 1,024-piece Pashto BPE SentencePiece (0 unknowns across 920,365 training tokens; 0.09% `<unk>` rate on CV26).
- **Stages:** 1,000 frozen-encoder steps (`lr_head=3e-3`) → 4,000 unfrozen steps (`lr_enc=1.2e-4`, `lr_head=4e-4`, `model.use_zapformer=True`, `zap_aux_loss_scale=0.05`, SpecAugment) → 3-checkpoint soup → 600 INT4 QAT steps (`lr=5e-5`).

## Pashto v2 (297.42h, ~50 min on 2× RTX 4090)

Script: `scripts/run_pashto_v4.sh`.
- **Expanded corpus (`data/cuts/mix_v4.json`, 232,515 clips, 297.42h):** Duration-balanced audio shares of 58% filtered Common Voice 26 train (250.38h, 211,430 clips, 210,483 unique normalized sentences), 20% cleaned Meta Omnilingual (17.82h), 14% cleaned FLEURS (8.17h), and 8% deduplicated CV20+CV22 `other` (21.05h, capped at 2 clips per normalized sentence).
- **Streaming geometry fix (`configs/zapformer_ps.json`):** Changed `chunk-size` from `16,32,64,-1` / `left-context-frames` `64,128,256,-1` to `16,16,32,64,-1` / `128,64,128,256,-1`, and locked validation to fixed `(16, 128)` so training, checkpoint selection, and `export_tzf_zapformer.py` deployment geometry match.
- **Stage 1 (8,000 float steps from v1 soup):** `lr_enc=8e-5`, `lr_head=2.5e-4`, `weight_decay=0.01`, SpecAugment + Lhotse `PerturbSpeed([0.95, 1.05], p=0.3)`. Streaming `VALID(16,128)` loss dropped from `0.1816` to `0.1607`. Top-3 checkpoints (`4500`, `5500`, `6000`) averaged via `scripts/select_top_checkpoints.py`.
- **Stage 2 (800 export-matched INT4 QAT steps):** Mirrors `export_tzf_zapformer.py:155–183` 1-to-1 across all 166 quantized tensors, frozen decoder/joiner, `lr=4e-5`. `VALID(16,128)` improved `0.1633 → 0.1626`. Exported deterministically (`mtime=0`) to `models/ps_tinyasr_v2.tzf.gz` (`34.15 MiB`, `sha256: 493a907de026cefdfd0501db946bd6f2103960e6c66be41e4f00e2199747fadf`).

## Dari (`prs`) zero-shot baseline

Telegram's shipped Persian model (`fa.tzf`, 34 MiB) scored **11.88% Norm WER / 3.16% Norm CER** zero-shot on 40 test clips from `latif98/whisper-dari-16k` on CPU. Inspected clips in that dataset lean toward formal/Iranian-register Persian rather than colloquial Kabuli or Herati Dari, so evaluation on genuine Afghan Dari speech is still needed before deciding whether Dari warrants a dedicated fine-tune.

## Repository layout

- `configs/zapformer_ps.json` — Zapformer v10 c6 streaming config for Pashto (1,024 BPE).
- `scripts/normalize_pashto.py` — Pashto text cleaning and strict/normalized WER/CER helpers.
- `scripts/prepare_pashto_data.py`, `scripts/add_extra_pashto_data.py`, `scripts/prepare_cv26_data.py` — dataset ingestion, leakage/speaker/sentence-cap filtering, FLAC conversion, and duration-balanced mixtures.
- `scripts/make_encoder_init.py` — extracts vocab-independent warm-start tensors from Persian `fa`.
- `scripts/train_pashto_adamw.py`, `scripts/run_pashto_v3.sh`, `scripts/run_pashto_v4.sh` — dual-GPU DDP training, `(16,128)` streaming validation, and export-matched INT4 QAT pipelines.
- `scripts/average_checkpoints.py`, `scripts/select_top_checkpoints.py` — validation-ranked checkpoint soup averaging.
- `scripts/export_zapformer.py` — QAT-aware deterministic `.tzf.gz` exporter.
- `scripts/eval_tzf.py`, `scripts/benchmark_baselines.py`, `scripts/make_charts.py` — Rust CPU evaluator, Hugging Face baseline runner, and chart generator.
- `scripts/transcribe.py` — offline local audio file transcription CLI.
- `tools/tinyasr-eval/` — zero-dependency Rust CLI wrapping `tinyasr::Transcription`.
- `results/` — saved JSON evaluation summaries for v1, v2, QAT ablation, and all 9 baseline contenders.
