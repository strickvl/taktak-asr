# tinyasr-pashto-dari

Offline, streaming, CPU-only Pashto (`ps`) and Dari (`prs`) speech-to-text built on Telegram's [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (`Zapformer v10 c6`, Apache-2.0) and its zero-dependency Rust runtime ([dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)). Unofficial community fine-tune derived from Telegram's float32 Persian (`fa`) checkpoint.

Target use case: transcribing sensitive local audio recordings from research trips completely offline on a laptop or phone, with no cloud API and no GPU.

## Pashto v2 results (`models/ps_tinyasr_v2.tzf.gz`)

Evaluated in the real INT4 Rust CPU runtime (`tinyasr-eval`, `beam=4`, `threads=4`, `chunk_ms=320`) across 6 public held-out benchmarks covering **6,725 clips (14.78 hours of audio)**, compared apples-to-apples against Pashto v1 on the exact same text normalizer.

- **Model size:** `34.15 MiB` (`sha256: 493a907de026cefdfd0501db946bd6f2103960e6c66be41e4f00e2199747fadf`, deterministic gzip `mtime=0`).
- **CPU speed:** `56.3x` real-time on 4 CPU threads (`71x` on long clips, zero GPU).

| Benchmark | Dialect / Domain | Clips | Hours | v1 Norm WER | **v2 Norm WER** | Δ WER | v1 Norm CER | **v2 Norm CER** | v2 Strict WER |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `test_fleurs` | Google FLEURS `ps_af` (read) | 495 | 1.69 | 33.02% *(31.91% no-digit)* | **30.08%** *(29.03% no-digit)* | -2.94 | 14.65% | **13.18%** | 37.25% |
| `test_cv22_clean` | Common Voice 22 `ps` test (overlap-free) | 3,576 | 5.55 | 22.59% | **17.84%** | -4.75 | 8.29% | **6.30%** | 25.98% |
| `test_cv26` | Common Voice 26 `ps` test (2,000-clip sample) | 2,000 | 3.04 | 23.74% | **17.76%** | -5.98 | 10.75% | **8.09%** | 22.82% |
| `test_omni_pbt` | Omnilingual Southern (Kandahari) | 200 | 1.40 | 18.79% | **16.23%** | -2.56 | 7.83% | **6.86%** | 24.50% |
| `test_omni_pbu` | Omnilingual Northern (Peshawari) | 188 | 1.33 | 15.92% | **13.51%** | -2.41 | 5.50% | **4.57%** | 18.91% |
| `test_omni_pst` | Omnilingual Central (Khost–Waziristan) | 266 | 1.77 | 11.56% | **9.85%** | -1.71 | 4.04% | **3.40%** | 13.66% |
| **5-bench core avg** | **`fleurs`, `cv22_clean`, `pbt`, `pbu`, `pst`** | **4,725** | **11.74** | **20.38%** | **17.50%** | **-2.88** | **8.06%** | **6.86%** | **24.06%** |
| **6-bench public avg** | **All 6 public held-out sets** | **6,725** | **14.78** | **20.94%** | **17.55%** | **-3.39** | **8.51%** | **7.07%** | **23.85%** |

### Export-matched INT4 QAT verification (all 5 core benchmarks)

Matching `apply_qat()` 1-to-1 to `export_tzf_zapformer.py` (166 quantized tensors: `59.24M` INT4 group-64, `0.92M` INT8 group-64, `1.70M` INT8 per-row; 0 FP32 weights falsely fake-quantized) improved every single core benchmark over direct post-training INT4 export (`models/ps_v4_preqat.tzf.gz`):

| Benchmark | Pre-QAT INT4 Norm WER | Post-QAT INT4 Norm WER | Δ WER | Pre-QAT Norm CER | Post-QAT Norm CER |
|---|---:|---:|---:|---:|---:|
| `test_fleurs` | 30.59% | **30.08%** | -0.51 | 13.52% | **13.18%** |
| `test_cv22_clean` | 18.05% | **17.84%** | -0.21 | 6.38% | **6.30%** |
| `test_omni_pbt` | 16.47% | **16.23%** | -0.24 | 6.95% | **6.86%** |
| `test_omni_pbu` | 13.73% | **13.51%** | -0.22 | 4.82% | **4.57%** |
| `test_omni_pst` | 10.13% | **9.85%** | -0.28 | 3.51% | **3.40%** |
| **5-bench core avg** | **17.79%** | **17.50%** | **-0.29** | **7.03%** | **6.86%** |

### Scoring rules and caveats

- **Strict vs Normalized WER/CER (`scripts/normalize_pashto.py`):** Punctuation, XML annotation tags (`<hesitation>`, `<noise>`), bullets (`•`), and short-vowel diacritics are stripped in **both** modes, and pure keyboard variants (`ك→ک`, `گ→ګ`, `ى→ی`, Urdu *heh* variants `→ ه`) are folded in both modes. **Strict** scoring preserves all 5 distinct Pashto *yeh* forms (`ی / ي / ې / ۍ / ئ`) and *alef* forms; **Normalized** scoring folds *yeh*/*alef*/*ZWNJ* orthographic variants.
- **Speaker-disjointness caveat on CV26:** All CV22 and CV26 dev/test clip IDs (34,455), all 1,069 known CV22 dev/test speakers (dropping 1,703 clips), and all 34,826 normalized eval texts (dropping 456 clips) were excluded from CV26 training. However, the preprocessed CV26 mirror omits `client_id` for clips added after CV22 (208,893 of 211,430 kept clips), so `test_cv22_clean` cannot be guaranteed 100% speaker-disjoint against post-CV22 recordings. FLEURS, all three Omnilingual dialects, and official `test_cv26` provide clean held-out validation.
- **Digits on FLEURS:** 12.3% of `test_fleurs` references contain ASCII digits (which ASR spells out as words); digit-free FLEURS Norm WER is **29.03%** (v1: 31.91%).
- **Note on `Sabtain-Dev/Pashto-ASR-Dataset`:** Audited and excluded from both training and benchmarking. Its `General` split duplicates FLEURS (waveform correlation > 0.9996 on 289/400 sampled clips, including 38 test clips), and its domain splits (`Agriculture`, `Health`, `Services`, `Food_Services`) contain machine-garbled non-Pashto reference transcripts.

## Dari (`prs`) zero-shot baseline

Telegram's shipped Persian model (`fa.tzf`, 34 MiB) scored **11.88% Norm WER / 3.16% Norm CER** zero-shot on 40 test clips from `latif98/whisper-dari-16k` on CPU. Inspected clips in that dataset lean toward formal/Iranian-register Persian rather than colloquial Kabuli or Herati Dari, so evaluation on genuine Afghan Dari recordings is still needed before deciding whether Dari needs a dedicated fine-tune.

## Training corpus & recipe

- **Pashto v1 (72.75h, 40,685 clips, ~31 min on 2× RTX 4090, `scripts/run_pashto_v3.sh`):** Cross-lingual warm start from Telegram's float32 `fa` checkpoint (567/574 vocab-independent tensors). Unfreezing the encoder while the 7 new Pashto output tensors are random destroys the pretrained encoder within ~500 steps (effective rank collapsed from 125.9 to 7.3 under AdamW and 2.5 under ScaledAdam). Freezing the encoder for 1,000 head-alignment steps (`lr_head=3e-3`) before gentle full fine-tuning (`lr_enc=1.2e-4`, `lr_head=4e-4`, `model.use_zapformer=True`) solved this completely.
- **Pashto v2 (297.42h, 232,515 clips, ~50 min on 2× RTX 4090, `scripts/run_pashto_v4.sh`):**
  - **Expanded corpus (`data/cuts/mix_v4.json`, duration-balanced):** Filtered Common Voice 26 train (`250.38h`, 211,430 clips, 210,483 unique normalized sentences — 58% audio share), cleaned Meta Omnilingual `pbt`/`pbu`/`pst` (`17.82h` — 20% share), cleaned FLEURS `ps_af` (`8.17h` — 14% share), and deduplicated/capped CV20+CV22 `other` (`21.05h` — 8% share).
  - **Streaming alignment fix:** Updated `configs/zapformer_ps.json` to `"chunk-size": "16,16,32,64,-1"` and `"left-context-frames": "128,64,128,256,-1"` so training and validation directly match the `(16, 128)` geometry hardcoded by `export_tzf_zapformer.py`.
  - **Stage 1 (8,000 steps from v1 float soup, `tok_v2`):** `lr_enc=8e-5`, `lr_head=2.5e-4`, `weight_decay=0.01`, SpecAugment + Lhotse `PerturbSpeed([0.95, 1.05], p=0.3)`, `VALID(16,128)` dropped `0.1816 → 0.1607`. Top-3 validation checkpoints (`4500`, `5500`, `6000`) averaged via `scripts/select_top_checkpoints.py`.
  - **Stage 2 (800 export-matched INT4 QAT steps):** Frozen decoder/joiner, `lr=4e-5`, `VALID(16,128)` improved `0.1633 → 0.1626`, exported deterministically to `models/ps_tinyasr_v2.tzf.gz`.

## Usage

Transcribe any local audio file (`.wav`, `.flac`, `.mp3`, `.m4a`, `.ogg`) completely offline on CPU:

```bash
.venv/bin/python scripts/transcribe.py path/to/recording.m4a
```

Run the full 6-benchmark CPU evaluation:

```bash
.venv/bin/python scripts/eval_tzf.py \
  --model models/ps_tinyasr_v2.tzf.gz --lang ps --beam 4 --threads 4 \
  --out-json results/ps_tinyasr_v2_eval.json \
  --preds-dir results/preds_v2 \
  data/manifests/test_fleurs.jsonl \
  data/manifests/test_cv22_clean.jsonl \
  data/manifests/test_cv26.jsonl \
  data/manifests/test_omni_pbt.jsonl \
  data/manifests/test_omni_pbu.jsonl \
  data/manifests/test_omni_pst.jsonl
```

## Licensing & attribution

- Base architecture and `fa` warm-start checkpoint: [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (Apache-2.0; upstream pretraining credits YODAS v3, CC BY 3.0).
- Training/evaluation corpora: [Mozilla Common Voice](https://commonvoice.mozilla.org/) (CC0-1.0; do not attempt to identify speakers), [Meta Omnilingual ASR Corpus](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus) (CC BY 4.0), [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0). Note: v2 CV26 audio was fetched from the preprocessed Kaggle mirror (`karimnaimy/pashto-common-voice-26-0-preprocessed`, which declares CC BY-SA 4.0 on its mirror card); before a public Apache-2.0 model release on Hugging Face, verify or re-pull directly from Mozilla Data Collective (CC0-1.0) to keep licensing unambiguous.

## Layout

- `configs/zapformer_ps.json` — Zapformer v10 c6 streaming config for Pashto (1,024 BPE).
- `scripts/normalize_pashto.py` — Pashto text cleaning and strict/normalized WER/CER helpers.
- `scripts/prepare_pashto_data.py`, `scripts/add_extra_pashto_data.py`, `scripts/prepare_cv26_data.py` — dataset download, leakage/speaker/sentence-cap filtering, FLAC conversion, and duration-balanced mixtures.
- `scripts/make_encoder_init.py` — extracts vocab-independent warm-start tensors from Persian `fa`.
- `scripts/train_pashto_adamw.py`, `scripts/run_pashto_v3.sh`, `scripts/run_pashto_v4.sh` — dual-GPU training, streaming validation, and export-matched INT4 QAT pipelines.
- `scripts/average_checkpoints.py` & `scripts/select_top_checkpoints.py` — validation-ranked checkpoint soup averaging.
- `scripts/export_zapformer.py` — QAT-aware deterministic `.tzf.gz` exporter.
- `scripts/eval_tzf.py` & `scripts/transcribe.py` — batch benchmark runner (with full prediction logging and digit-free scoring) and offline local file CLI.
- `tools/tinyasr-eval/` — zero-dependency Rust CLI wrapping `tinyasr::Transcription`.
- `results/` — saved JSON evaluation summaries (`ps_tinyasr_v1_eval.json`, `ps_tinyasr_v2_eval.json`, `ps_v2_preqat_all5.json`).
