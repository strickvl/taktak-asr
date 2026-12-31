# Benchmarks and evaluation notes

All models were evaluated on the exact same 6 held-out public Pashto benchmarks (6,725 clips, 14.78 hours) using `scripts/normalize_pashto.py`.

## Full per-benchmark Norm WER (%)

| Model | Size | 4-Thread CPU | `test_fleurs` (495) | `test_cv22_clean` (3,576) | `test_cv26` (2,000) | `test_omni_pbt` Southern (200) | `test_omni_pbu` Northern (188) | `test_omni_pst` Central (266) | **6-Bench Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nassimjp/whisper-v1-pashto-turbo` | ~1.54 GiB | 1.09× RT | **27.81%** | **16.19%** | **16.57%** | 17.41% | 13.99% | **8.76%** | **16.79%** |
| **`ps_tinyasr_v2` (ours, INT4)** | **34.15 MiB** | **56.3× RT** | 30.08% | 17.84% | 17.76% | **16.23%** | **13.51%** | 9.85% | **17.55%** |
| `ps_tinyasr_v1` (ours, INT4) | 34.15 MiB | 61.9× RT | 33.02% | 22.59% | 23.74% | 18.79% | 15.92% | 11.56% | 20.94% |
| `hf-audio/omniasr-ctc-1b-v2` | ~1.86 GiB | 3.39× RT | 32.02% | 26.52% | 28.61% | 19.48% | 15.85% | 13.47% | 22.66% |
| `mibarhim/whisper-small-pashto` | ~461 MiB | 2.63× RT | 37.43% | 24.59% | 26.21% | 26.43% | 22.13% | 16.40% | 25.53% |
| `Nasimbahar/pashto-ghag-whisper-medium` | ~1.46 GiB | 1.05× RT | 33.19% | 16.31% | 17.36% | 38.26% | 30.30% | 21.25% | 26.11% |
| `uzair0/Katib-ASR` (Whisper Large v3) | ~2.95 GiB | 0.62× RT | 39.99% | 28.85% | 30.22% | 28.84% | 23.77% | 20.42% | 28.68% |
| `hf-audio/omniasr-ctc-300m-v2` | ~600 MiB | 8.87× RT | 41.53% | 39.39% | 41.94% | 29.83% | 25.54% | 23.56% | 33.63% |
| `ihanif/wav2vec2-xls-r-300m-pashto` | ~602 MiB | 8.37× RT | 44.51% | 62.96% | 66.61% | 56.31% | 45.02% | 58.04% | 55.57% |
| `openai/whisper-large-v3` (stock) | ~2.95 GiB | 0.60× RT | 79.79% | 84.11% | 86.99% | 73.05% | 73.13% | 71.28% | 78.06% |
| `openai/whisper-tiny` (stock) | ~75 MiB | 13.73× RT | 121.63% | 139.02% | 145.67% | 128.08% | 143.91% | 138.67% | 136.16% |

Notes on benchmark methodology:
- All clips across all 6 test sets are `<= 30.0s`, so Whisper baselines run in clean single-window batches with no chunk-boundary truncation.
- `OmniASRForCTC` (`hf-audio/omniasr-ctc-*`) uses token `0` (`<s>`) as its CTC blank token (`ParakeetTokenizer`), so `scripts/benchmark_baselines.py` explicitly collapses consecutive duplicates and strips blank `0` before decoding.
- 4-thread CPU speed was measured on the exact same CPU (`keukegen`, `torch.set_num_threads(4)` for PyTorch baselines, `--threads 4` for Rust `tinyasr-eval`) using 6 representative Pashto clips (65.6s of audio) after warmup.
- Full JSON summaries for every model are saved in `results/ps_tinyasr_v1_eval.json`, `results/ps_tinyasr_v2_eval.json`, and `results/baselines/*.json`.

## INT4 QAT vs direct post-training INT4 export (`ps_tinyasr_v2`)

Matching `apply_qat()` 1-to-1 to `export_tzf_zapformer.py` (166 quantized tensors: 59.24M INT4 group-64, 0.92M INT8 group-64, 1.70M INT8 per-row; zero FP32 weights falsely fake-quantized) improved every single core benchmark over direct post-training INT4 export (`models/ps_v4_preqat.tzf.gz`):

| Benchmark | Pre-QAT Norm WER | Post-QAT Norm WER | Δ WER | Pre-QAT Norm CER | Post-QAT Norm CER |
|---|---:|---:|---:|---:|---:|
| `test_fleurs` | 30.59% | **30.08%** | -0.51 | 13.52% | **13.18%** |
| `test_cv22_clean` | 18.05% | **17.84%** | -0.21 | 6.38% | **6.30%** |
| `test_omni_pbt` | 16.47% | **16.23%** | -0.24 | 6.95% | **6.86%** |
| `test_omni_pbu` | 13.73% | **13.51%** | -0.22 | 4.82% | **4.57%** |
| `test_omni_pst` | 10.13% | **9.85%** | -0.28 | 3.51% | **3.40%** |
| **5-bench core avg** | **17.79%** | **17.50%** | **-0.29** | **7.03%** | **6.86%** |

## Scoring rules (`scripts/normalize_pashto.py`)

- **Shared cleanup (both modes):** Unicode NFC normalization, strip XML annotation tags (`<hesitation>`, `<noise>`) and bracket tags (`[unclear]`, `[disfluency]`, `[laugh]`), strip bullets (`•`), strip short-vowel diacritics (harakat), strip punctuation, and fold pure keyboard variants (`ك→ک`, `گ→ګ`, `ى→ی`, Urdu *heh* variants `→ ه`).
- **Strict WER/CER:** Preserves all five distinct Pashto *yeh* characters (`ی / ي / ې / ۍ / ئ`) and *alef* forms.
- **Normalized WER/CER:** Collapses *yeh* variants (`ي/ې/ۍ/ئ → ی`), *alef* forms (`آ/أ/إ → ا`), `ة → ه`, and `ZWNJ → space`.

## Additional dataset audits

- **Common Voice Spontaneous Speech 6.0 (Pashto, CC0-1.0, `test` split = 95 long-form clips, 1.75h, mean 66.2s):** Zero-shot streaming inference (no chunking) dropped from **53.87% Norm WER** (v1) to **50.12% Norm WER** (v2) at 52.3× real-time on 4 CPU threads. Note that several test references in this raw split are short paraphrases rather than verbatim transcripts; v3 will filter by vote count and character rate.
- **`Sabtain-Dev/Pashto-ASR-Dataset` (excluded):** Audited and dropped from both training and evaluation. Its `General` split duplicates Google FLEURS (waveform cross-correlation > 0.9996 on 289/400 sampled clips, including 38 test clips), and its remaining five domains (`Agriculture`, `Food_Services`, `Health1`, `Health2`, `Services`) contain machine-garbled Urdu/Persian approximations rather than clean Pashto ground truth.
- **CV26 speaker-disjointness caveat:** All 34,455 CV22 and CV26 dev/test clip IDs, all 1,069 known CV22 dev/test speakers (dropping 1,703 clips), and all 34,826 normalized eval texts (dropping 456 clips) were filtered out of CV26 training. Because the preprocessed Kaggle mirror omits `client_id` for clips added after CV22 (208,893 of 211,430 kept clips), `test_cv22_clean` cannot be proven 100% speaker-disjoint against post-CV22 recordings. FLEURS, all three Omnilingual dialects, and official `test_cv26` remain clean held-out checks.
