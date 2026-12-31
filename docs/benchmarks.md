# Benchmarks and evaluation notes

All models were evaluated on the exact same 6 held-out public Pashto benchmarks (6,725 clips, 14.78 hours) using `scripts/normalize_pashto.py`. Pashto v3 was also evaluated on official speaker-disjoint Common Voice 28.0 (`test_cv28`, 2,014 clips) and Common Voice Spontaneous Speech 6.0 (`test_cv_spontaneous_clean`, 85 long-form clips).

## Full per-benchmark Norm WER (%)

| Model | Size | 4-Thread CPU | `test_fleurs` (495) | `test_cv22_clean` (3,576) | `test_cv26` (2,000) | `test_omni_pbt` Southern (200) | `test_omni_pbu` Northern (188) | `test_omni_pst` Central (266) | **6-Bench Avg** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `nassimjp/whisper-v1-pashto-turbo` | ~1.54 GiB | 1.09× RT | **27.81%** | **16.19%** | **16.57%** | 17.41% | 13.99% | **8.76%** | **16.79%** |
| **TakTak (`taktak-ps.tzf.gz`, clean Apache-2.0/CC0)** | **34.15 MiB** | **113.2× RT** | 29.74% *(28.51% nd)* | 17.29% | 17.77% | **15.95%** | **12.76%** | 9.24% | **17.12%** |
| `ps_tinyasr_v2` (ours, Kaggle CV26) | 34.15 MiB | 56.3× RT | 30.08% *(29.03% nd)* | 17.84% | 17.76% | 16.23% | 13.51% | 9.85% | 17.55% |
| `ps_tinyasr_v1` (ours, 72.8h) | 34.15 MiB | 61.9× RT | 33.02% *(31.91% nd)* | 22.59% | 23.74% | 18.79% | 15.92% | 11.56% | 20.94% |
| `hf-audio/omniasr-ctc-1b-v2` | ~1.86 GiB | 3.39× RT | 32.02% | 26.52% | 28.61% | 19.48% | 15.85% | 13.47% | 22.66% |
| `mibarhim/whisper-small-pashto` | ~461 MiB | 2.63× RT | 37.43% | 24.59% | 26.21% | 26.43% | 22.13% | 16.40% | 25.53% |
| `Nasimbahar/pashto-ghag-whisper-medium` | ~1.46 GiB | 1.05× RT | 33.19% | 16.31% | 17.36% | 38.26% | 30.30% | 21.25% | 26.11% |
| `uzair0/Katib-ASR` (Whisper Large v3) | ~2.95 GiB | 0.62× RT | 39.99% | 28.85% | 30.22% | 28.84% | 23.77% | 20.42% | 28.68% |
| `hf-audio/omniasr-ctc-300m-v2` | ~600 MiB | 8.87× RT | 41.53% | 39.39% | 41.94% | 29.83% | 25.54% | 23.56% | 33.63% |
| `ihanif/wav2vec2-xls-r-300m-pashto` | ~602 MiB | 8.37× RT | 44.51% | 62.96% | 66.61% | 56.31% | 45.02% | 58.04% | 55.57% |
| `openai/whisper-large-v3` (stock) | ~2.95 GiB | 0.60× RT | 79.79% | 84.11% | 86.99% | 73.05% | 73.13% | 71.28% | 78.06% |
| `openai/whisper-tiny` (stock) | ~75 MiB | 13.73× RT | 121.63% | 139.02% | 145.67% | 128.08% | 143.91% | 138.67% | 136.16% |

*(nd = digit-free FLEURS Norm WER, excluding the 12.3% of FLEURS references containing ASCII digits.)*

## Additional CC0 benchmarks (v3 vs v2)

| Benchmark | Clips | Hours | v2 Norm WER | **v3 Norm WER** | Δ WER | v3 Norm CER | v3 Strict WER |
|---|---:|---:|---:|---:|---:|---:|---:|
| `test_cv28` (official CV28 test, 100% speaker-disjoint) | 2,014 | 3.05 | 15.44% | **14.36%** | -1.08 | 5.80% | 20.16% |
| `test_cv_spontaneous_clean` (CC0 long-form ~66s monologues) | 85 | 1.55 | 39.54% | **34.55%** | -4.99 | 18.06% | 39.64% |
| `test_cv_spontaneous` (raw unfiltered 95 clips) | 95 | 1.75 | 50.12% | **45.40%** | -4.72 | 28.67% | 50.30% |

## Export-matched INT4 QAT verification

Mirroring `export_tzf_zapformer.py:155–183` 1-to-1 inside `apply_qat()` (166 quantized tensors: 59.24M INT4 group-64, 0.92M INT8 group-64, 1.70M INT8 per-row; zero FP32 weights falsely fake-quantized) consistently improved over direct post-training INT4 export across both v2 and v3:

- **v3 (`models/ps_v5_preqat.tzf.gz` → `models/ps_tinyasr_v3.tzf.gz`):** 4-set (`fleurs` + 3 Omni dialects) macro Norm WER improved `17.17% → 17.03%` and Norm CER improved `6.96% → 6.81%` (`test_omni_pbu` `13.15% → 12.83%`, `test_omni_pst` `9.43% → 9.27%`, `test_fleurs` `30.11% → 30.01%`).
- **v2 (`models/ps_v4_preqat.tzf.gz` → `models/ps_tinyasr_v2.tzf.gz`):** 5-set core macro Norm WER improved `17.79% → 17.50%` across every single benchmark (`results/ps_v2_preqat_all5.json`).

## Methodology and scoring rules (`scripts/normalize_pashto.py`)

- All clips in the 6 head-to-head benchmarks are `<= 30.0s`, so Whisper baselines run in clean single-window batches with no chunk truncation.
- `OmniASRForCTC` (`hf-audio/omniasr-ctc-*`) uses token `0` (`<s>`) as its CTC blank token (`ParakeetTokenizer`), so `scripts/benchmark_baselines.py` explicitly collapses consecutive repeats and strips blank `0` before decoding.
- 4-thread CPU speed was measured on the exact same machine (AMD Ryzen 9 7950X, `torch.set_num_threads(4)` for PyTorch baselines, `--threads 4` for Rust `tinyasr-eval` built with `patches/tinyasr-x86-speed.patch` and `-C target-cpu=native`; unpatched stock `tinyasr` ran at 53.3× RT with 17.19% Norm WER). See [docs/rust_speed_experiment.md](rust_speed_experiment.md) for the full 5-run alternating A/B speed breakdown and 16-core batch throughput.
- **Shared cleanup (both modes):** Unicode NFC normalization, strip XML tags (`<hesitation>`, `<noise>`) and bracket tags (`[unclear]`, `[disfluency]`, `[laugh]`), strip bullets (`•`), strip harakat diacritics, strip punctuation, and fold pure keyboard variants (`ك→ک`, `گ→ګ`, `ى→ی`, Urdu *heh* variants `→ ه`).
- **Strict WER/CER:** Preserves all five distinct Pashto *yeh* characters (`ی / ي / ې / ۍ / ئ`) and *alef* forms. **Normalized WER/CER:** Collapses *yeh* variants (`ي/ې/ۍ/ئ → ی`), *alef* forms (`آ/أ/إ → ا`), `ة → ه`, and `ZWNJ → space`.

## Dataset quality audits

- **`Sabtain-Dev/Pashto-ASR-Dataset` (excluded):** Its `General` split duplicates Google FLEURS (waveform cross-correlation > 0.9996 on 289/400 sampled clips, including 38 test clips), and its remaining five domains (`Agriculture`, `Food_Services`, `Health1`, `Health2`, `Services`) contain machine-garbled Urdu/Persian approximations rather than clean Pashto ground truth.
- **v3 CV28 speaker disjointness:** All 5,124 `client_id`s from CV22 `dev`/`test` and CV28 `dev`/`test` were blocked from CV28 training (dropping 18,675 clips), alongside 34,545 eval stems and 334,517 eval-text matches. Power-contributor dominance was capped at 800 clips per speaker (dropping 1,902,005 repetitive contributor clips and keeping 1,606 balanced unique speakers).
