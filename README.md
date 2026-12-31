# tinyasr-pashto-dari

Offline, streaming, CPU-only Pashto (`ps`) and Dari (`prs`) speech-to-text built on Telegram's [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (`Zapformer v10 c6`) and its zero-dependency Rust runtime ([dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)).

Target use case: transcribing sensitive local audio recordings from research trips completely offline on a laptop or phone, with no cloud API and no GPU.

## Pashto v1 results (`models/ps_tinyasr_v1.tzf.gz`)

Evaluated in the real INT4 Rust CPU runtime (`tinyasr-eval`, `beam=4`, `threads=4`, `chunk_ms=320`) across 5 held-out benchmarks covering 4,757 clips (11.78 hours of audio). Zero exact normalized text overlap on FLEURS and all three Omnilingual dialects (0.77% on official Common Voice 22 train/test after punctuation and *yeh* normalization).

| Benchmark | Dialect / Domain | Clips | Hours | Norm WER | Norm CER | Strict WER | Strict CER | CPU Speed (4 threads) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `test_fleurs` | Google FLEURS `ps_af` (read) | 495 | 1.69 | 33.02% | 14.65% | 39.70% | 17.14% | 52.4x RT |
| `test_cv22` | Common Voice 22 `ps` test | 3,608 | 5.59 | 23.52% | 8.60% | 30.99% | 11.08% | 57.3x RT |
| `test_omni_pbt` | Omnilingual Southern (Kandahari) | 200 | 1.40 | 18.80% | 7.85% | 26.93% | 10.33% | 58.8x RT |
| `test_omni_pbu` | Omnilingual Northern (Peshawari) | 188 | 1.33 | 16.82% | 7.15% | 21.99% | 8.82% | 54.8x RT |
| `test_omni_pst` | Omnilingual Central (Khost–Waziristan) | 266 | 1.77 | 11.61% | 4.17% | 15.75% | 5.35% | 63.1x RT |
| **5-bench macro avg** | **All 5 held-out sets** | **4,757** | **11.78** | **20.75%** | **8.48%** | **27.07%** | **10.54%** | **57.2x RT** |

- **Model size:** `34.15 MiB` (`models/ps_tinyasr_v1.tzf.gz`, INT4 group-64 quantized encoder + INT8 decoder/joiner/embeddings).
- **INT4 QAT effect:** 600 steps of fake-quantization-aware training improved every benchmark over direct post-training INT4 export (`models/ps_v3_preqat.tzf.gz`), e.g. `test_omni_pst` dropped `12.08% → 11.61%` Norm WER and `test_fleurs` dropped `33.24% → 33.02%`.
- **Normalization note:** Training preserves all 5 distinct Pashto *yeh* forms (`ی / ي / ې / ۍ / ئ`). Strict WER/CER scores exact punctuation and *yeh* spelling; Normalized WER/CER folds *yeh*/*kaf*/*alef* variants and strips punctuation. Full per-benchmark JSON outputs live in `results/ps_tinyasr_v1_eval.json` and `results/ps_preqat_other4.json`.

## Dari (`prs`) zero-shot baseline

Telegram's shipped Persian model (`fa.tzf`, 34 MiB) scored **11.88% Norm WER / 3.16% Norm CER** zero-shot on 40 test clips from `latif98/whisper-dari-16k` on CPU. Caveat: inspected clips in that dataset lean toward formal/Iranian-register Persian rather than colloquial Kabuli or Herati Dari, so evaluation on genuine Afghan Dari recordings is still needed before deciding whether Dari needs a dedicated fine-tune.

## Training data & recipe (72.75 hours, ~31 minutes on 2× RTX 4090)

- **Training corpus (`40,685` clips, `72.75h`, 16 kHz mono FLAC):** Common Voice 22 `other` (`30.87h`, zero downvotes, disjoint from eval), Meta Omnilingual `pbt`/`pbu`/`pst` train (`17.82h`), Common Voice 20 (`9.43h`, disjoint), Google FLEURS `ps_af` train (`8.18h`), and Common Voice 22 `train` (`6.45h`).
- **Duration-balanced mixture (`data/cuts/mix_v3.json`):** Utterance weights scaled by inverse mean duration so audio time is balanced at 35% Omnilingual, 30% CV22 `other`, 15% FLEURS, 12% CV22 `train`, and 8% CV20.
- **Tokenizer:** 1,024-piece Pashto BPE SentencePiece trained on all 40,685 training transcripts (0 unknown tokens across 920,365 tokens).
- **Warm start (`scripts/make_encoder_init.py`):** Transfers 567/574 vocabulary-independent tensors from Telegram's float32 Persian (`fa`) Zapformer checkpoint (dropping only the 7 embedding/output-projection tensors).
- **Why naive fine-tuning fails:** Unfreezing the Persian encoder while the 7 new Pashto output tensors are still random noise destroys the pretrained encoder representations within ~500 steps (effective rank collapsed from 125.9 to 7.3 under AdamW `4e-4` and 2.5 under ScaledAdam `2.3e-2`), trapping validation pruned loss near `0.71–0.83`.
- **Working 3-stage recipe (`scripts/run_pashto_v3.sh`):**
  1. **Head alignment (1,000 steps):** Freeze all 552 encoder parameters, train new Pashto heads at `lr=3e-3` without SpecAugment (`VALID` loss `3.71 → 0.344`).
  2. **Gentle full fine-tune (4,000 steps):** Unfreeze encoder at `lr_enc=1.2e-4`, `lr_head=4e-4`, enable `model.use_zapformer=True` (`zap_aux_loss_scale=0.05`) and SpecAugment (`VALID` loss `0.344 → 0.1795`). Average checkpoints `3000/3500/4000`.
  3. **INT4 QAT (600 steps):** Attach `all=4g64,join=8,dec=8,embed=8` fake-quantization parametrizations, freeze decoder and joiner, train at `lr=5e-5` (`VALID` loss `0.1849 → 0.1814`), and export `models/ps_tinyasr_v1.tzf.gz`.

## Usage

Transcribe any local audio file (`.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`) completely offline on CPU:

```bash
.venv/bin/python scripts/transcribe.py path/to/recording.m4a
```

Run the full 5-benchmark CPU evaluation:

```bash
.venv/bin/python scripts/eval_tzf.py \
  --model models/ps_tinyasr_v1.tzf.gz --lang ps --beam 4 --threads 4 \
  --out-json results/ps_tinyasr_v1_eval.json \
  data/manifests/test_fleurs.jsonl \
  data/manifests/test_cv22.jsonl \
  data/manifests/test_omni_pbt.jsonl \
  data/manifests/test_omni_pbu.jsonl \
  data/manifests/test_omni_pst.jsonl
```

Reproduce training from prepared cuts:

```bash
bash scripts/run_pashto_v3.sh
```

## Layout

- `configs/zapformer_ps.json` — Zapformer v10 c6 architecture config for Pashto (1,024 BPE).
- `scripts/normalize_pashto.py` — Pashto text cleaning and strict/normalized WER/CER helpers.
- `scripts/prepare_pashto_data.py` & `scripts/add_extra_pashto_data.py` — dataset download, leakage filtering, FLAC conversion, Lhotse CutSets, and SentencePiece training.
- `scripts/make_encoder_init.py` — builds the vocab-independent warm-start checkpoint from Persian `fa`.
- `scripts/train_pashto_adamw.py` & `scripts/run_pashto_v3.sh` — 3-stage dual-GPU training, QAT, and export pipeline.
- `scripts/average_checkpoints.py` — tensor-only checkpoint soup averaging.
- `scripts/export_zapformer.py` — QAT-aware `.tzf.gz` exporter.
- `scripts/eval_tzf.py` & `scripts/transcribe.py` — batch benchmark runner and local file transcription CLI.
- `tools/tinyasr-eval/` — zero-dependency Rust CLI wrapping `tinyasr::Transcription`.
- `results/` — saved JSON evaluation outputs.
