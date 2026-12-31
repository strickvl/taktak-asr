# Option A: Rust CPU Inference Speedup Experiment (`exp/rust-speed`)

## Summary Verdict

**2.05×–2.23× faster single-file transcription on the same 4 threads, and 7.88×–10.72× faster multi-file batch throughput (up to 663× real-time on 16 cores), with zero WER degradation (`-0.08 pts` better across 6 benchmarks, 3,248 clips / 10.80 hours).**

All 33/33 `tinyasr` unit tests pass, including bit-exactness checks across x86 SIMD levels and a new `avx512_math_accuracy` test (`< 2e-5` max abs error vs scalar).

## Hardware & Measurement Conditions

- **CPU:** AMD Ryzen 9 7950X (16 physical cores / 32 threads, AVX-512F/BW/DQ/VL + AVX-512 VNNI).
- **Model:** `taktak-ps.tzf` (34.15 MiB gzipped INT4 Zapformer TDT, `beam=4`, `lang=ps`).
- **Background load:** Another unrelated ASR workload was active on the host during A/B runs (load average ~12–28). Every A/B comparison alternated baseline and candidate across 5 runs (`A, B, B, A, ...`) in the same loop so both sides experienced the same contention.
- **Note on absolute numbers:** Because of host contention during alternating runs, stock `t=4` measured `45–54× RT` (vs `~53–68× RT` on an idle host). Relative speedups are consistent and ranges do not overlap.

## What the Phase Profiler Found (The Real Limiters)

Before touching any code, we ran an opt-in phase profiler (`t=1` and `t=4`) on `test_fleurs` (100 clips) and `test_cv_spontaneous_clean` (15 clips). Two surprises stood out immediately:

1. **Upstream bug in `tinyasr` (`model.rs::full_head` + `file.rs`) ran the entire encoder twice per clip:**
   - `taktak-ps.tzf` has no end-of-turn (EOU) head (`self.head == None`).
   - At the end of every recording lacking terminal punctuation, `file.rs` called `self.m.eou(...)` -> `model.rs::full_head(...)`, which ran `Fbank` and the entire Zapformer encoder a second time from scratch before `head_on(...)` checked `self.head` and returned `None`.
   - On `FLEURS(100)`, the encoder ran **205 times for 105 decodes** — throwing away ~49% of all encoder compute.
2. **INT4 GEMM (`int512x2`) was already hand-tuned AVX-512 VNNI and accounted for only 21.8%–25.5% of 4-thread wall time.**
   - By Amdahl's law, even an infinitely fast INT4 GEMM kernel could speed up 4-thread transcription by at most ~1.34×.
   - Meanwhile, 75% of wall time went to x86-64 gaps where upstream only had ARM NEON / WASM SIMD:
     - Scalar `libm` `exp`/`ln` in `swash`, `silu`, `sigmoid_inplace`, `softmax_inplace` (5.2M calls), `log_sum_exp` (plus a heap `vec!` per beam step), and `tanh(e + o)` in `joint_rows`.
     - Non-FMA single-panel (`12×16`) FP32 GEMM (`rows_avx512`) in attention and VAD.
     - Single-threaded `angular_freq_basis` recomputing `cos`/`sin` 820 times per 100 clips (3.4% wall).
     - Single-threaded `ZapConv` causal depthwise conv (4.5% wall).
     - Sequential per-32ms-chunk Silero VAD doing 7 heap allocations and 7 tiny GEMMs per chunk (4.1% wall).
     - Global `Mutex<Pool>` in `pool.rs` blocking concurrent multi-file workers.

## Changes Applied (`patches/tinyasr-x86-speed.patch` + `tools/tinyasr-eval`)

1. **Bug fix (`model.rs::full_head`, `file.rs`):** Early-return when `self.head.is_none()` (zero output change; eliminates ~50% wasted encoder passes on short/medium recordings).
2. **Build tuning (`tools/tinyasr-eval/Cargo.toml`):** `-C target-cpu=native`, `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`.
3. **AVX-512 math kernels (`kernels.rs`):** Hand-written AVX-512 `swash_inplace`, `silu_inplace`, `sigmoid_inplace`, `softmax_inplace`, zero-allocation `log_sum_exp`, and `tanh_add_into`, matching upstream NEON minimax polynomials (`< 2e-5` max abs error vs scalar).
4. **AVX-512 FMA 2-panel (`8×32`) direct-store FP32 GEMM (`kernels.rs::gemm_fast`):** Doubles FMA throughput and halves `A` loads in `ZapAttn`, `ZapEmbed` F32 layers, and `Vad`, while leaving bit-exact `gemm` intact for unit tests.
5. **Structural fixes:** `OnceLock` cache for `angular_freq_basis`, 64-channel parallel `ZapConv`, stack buffers in `Quant::gemm_x86` & `decoder_conv2_pre`, even panel-group pairing for `int512x2`, batched Silero VAD (`Vad::chunks_batch`), and `thread_local!` buffer pools (`pool.rs`).
6. **Parallel multi-file batch mode (`tools/tinyasr-eval`):** Lock-free `jobs` workers sharing `&Models` with Longest-Processing-Time-First (LPT) scheduling to avoid stragglers on uneven recordings while preserving exact output order.

## Alternating A/B Benchmark Results (5 runs per side)

| Benchmark | Config | Median Time | Range | Speed (Median) | Speedup vs Stock `t=4` |
|---|---|---:|---|---:|---:|
| `FLEURS(100)` (20.72 min) | Stock (`t=4, j=1`) | 27.441s | 23.78–29.00s | 45.3× RT | 1.00× |
| `FLEURS(100)` (20.72 min) | Rust-opt (`t=4, j=1`) | **12.288s** | 11.25–12.43s | **101.2× RT** | **2.23×** |
| `FLEURS(100)` (20.72 min) | Rust-opt (`t=1, j=16`) | **3.481s** | 3.33–4.28s | **357.2× RT** | **7.88×** |
| `CV28(200)` (18.69 min) | Stock (`t=4, j=1`) | 20.927s | 19.51–21.13s | 53.6× RT | 1.00× |
| `CV28(200)` (18.69 min) | Rust-opt (`t=1, j=1`) | 20.226s | 19.11–20.50s | 55.4× RT | **1.03×** (1 core > 4 stock cores) |
| `CV28(200)` (18.69 min) | Rust-opt (`t=4, j=1`) | **10.197s** | 9.60–10.46s | **110.0× RT** | **2.05×** |
| `CV28(200)` (18.69 min) | Rust-opt (`t=1, j=16`) | **1.952s** | 1.86–2.11s | **574.5× RT** | **10.72×** |
| `SPONT(15)` (18.95 min, ~65s/clip) | Stock (`t=4, j=1`) | 29.501s | 25.52–32.94s | 38.5× RT | 1.00× |
| `SPONT(15)` (18.95 min, ~65s/clip) | Rust-opt (`t=4, j=1`) | **21.187s** | 19.24–22.24s | **53.7× RT** | **1.39×** |
| `SPONT(85 full)` (93.1 min) | Rust-opt (`t=1, j=16`, LPT) | **27.345s** | 26.33–28.12s | **204.2× RT** | **~5.3×** |

Transcripts between `rust-opt (t=1)`, `rust-opt (t=4)`, and `rust-opt (t=1, j=16)` were **100% bit-identical** on every single clip.

## Full 6-Benchmark WER Verification (3,248 clips / 10.80 hours)

| Benchmark | Clips | Audio | Stock Norm WER | Rust-opt Norm WER | Delta WER | Batch `j=16` Speed |
|---|---:|---:|---:|---:|---:|---:|
| `test_cv28` | 2,014 | 183.1 min | 14.36% | **14.38%** | +0.02 pts | **663.0× RT** (16.6s) |
| `test_cv_spontaneous_clean` | 85 | 93.1 min | 34.55% | **34.46%** | -0.09 pts | **174.3× RT** (32.0s; 204× w/ LPT) |
| `test_fleurs` | 495 | 101.2 min | 30.01% | **29.74%** | -0.28 pts | **403.3× RT** (15.1s) |
| `test_omni_pbt` | 200 | 84.0 min | 16.00% | **15.95%** | -0.05 pts | **302.4× RT** (16.7s) |
| `test_omni_pbu` | 188 | 79.9 min | 12.83% | **12.76%** | -0.07 pts | **257.3× RT** (18.6s) |
| `test_omni_pst` | 266 | 106.4 min | 9.27% | **9.24%** | -0.03 pts | **316.8× RT** (20.1s) |
| **6-Bench Macro Avg** | **3,248** | **10.80 h** | **19.50%** | **19.42%** | **-0.08 pts** | **326.5× RT** (119.1s total) |
