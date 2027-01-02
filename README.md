# TakTak (ټک ټک)

An offline, streaming Pashto (`ps`) speech-to-text model that fits in **34 MB**, runs on a plain CPU with no GPU, and transcribes an hour of audio in about **32 seconds** on 4 CPU threads (or ~10 seconds across 16 cores).

*Named after Tak Tak Bazaar (ټک ټک بازار) in Kandahar, where the metalworkers' hammers make it nearly impossible to hear yourself speak.*

Built on Telegram's [TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) (`Zapformer v10 c6`, Apache-2.0) and its zero-dependency Rust runtime ([dkaraush/tinyasr](https://github.com/dkaraush/tinyasr)). TakTak is an unofficial community fine-tune started from Telegram's Persian (`fa`) float32 checkpoint, trained exclusively on Apache-2.0, CC0-1.0, and CC BY 4.0 data with strict speaker-disjoint splits.

- **Model weights (Hugging Face):** [strickvl/taktak-asr](https://huggingface.co/strickvl/taktak-asr) (`taktak-ps.tzf.gz`, 34.15 MiB)
- **Code & benchmarks (GitHub):** [strickvl/taktak-asr](https://github.com/strickvl/taktak-asr)

I built TakTak to transcribe sensitive field recordings and interviews locally on a laptop, without sending audio to a cloud API or needing a GPU.

## Quickstart

On macOS or Linux, install [uv](https://docs.astral.sh/uv/getting-started/installation/) and [stable Rust with Cargo](https://rustup.rs/). You’ll also need Bash, Git, curl and a system linker (Xcode Command Line Tools on macOS or `build-essential` on Ubuntu). Run these commands once on the computer you’ll use for transcription.

```bash
git clone https://github.com/strickvl/taktak-asr.git
cd taktak-asr
bash scripts/setup.sh
```

You can now disconnect from the internet. Replace `recording.m4a` with a local WAV, FLAC, MP3, M4A or Ogg file. To transcribe several recordings in order, pass their paths together.

```bash
.venv/bin/python scripts/transcribe.py recording.m4a
```

[Setup](scripts/setup.sh) creates a Python 3.12 environment, downloads the 34.15 MiB Pashto model and the voice detector, and builds the decoder with the [CPU speed patch](docs/rust_speed_experiment.md). It checks the weights and patched source against recorded SHA-256 hashes and skips TinyASR’s other language models. If a file fails verification, move it aside and rerun setup.

The [clean-install test](.github/workflows/clean-install.yml) uses one public [Google FLEURS](https://huggingface.co/datasets/google/fleurs) recording ([CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)). With networking blocked, it checks that the same clip produces identical text before and after two seconds of silence, and that silence produces no text.

## Why TakTak is different

Most open Pashto speech-to-text models are fine-tuned Whisper or wav2vec2 checkpoints. They weigh between 460 MB and 3 GB, need a GPU to run comfortably, and chop audio into 30-second windows. On a 4-thread CPU, the larger ones run around 0.6× to 1.1× real-time.

TakTak (`taktak-ps.tzf.gz`) sits in a different corner of the map. It is **34.15 MiB** quantized to INT4, streams continuously in 320 ms chunks with no 30-second limit, and runs at **113× real-time on 4 CPU threads** with our x86-64 AVX-512 runtime patch (`patches/tinyasr-x86-speed.patch`; 53× RT with unpatched stock `tinyasr`), and up to **575–663× real-time** when transcribing batches across 16 CPU cores.

![Accuracy vs Model Size](docs/charts/size_vs_wer.png)

![Accuracy vs 4-Thread CPU Speed](docs/charts/speed_vs_wer.png)

## Head-to-head benchmarks

Every model below was evaluated on the exact same 6 held-out Pashto test sets (**6,725 clips, 14.78 hours** across Common Voice 22, Common Voice 26, Google FLEURS, and Meta Omnilingual Southern, Northern, and Central Pashto) using the exact same Pashto text normalizer (`scripts/normalize_pashto.py`). CPU speed was measured on the same machine using 4 CPU threads.

| Model | Size | Streaming | 6-Bench Norm WER | 6-Bench Norm CER | 4-Thread CPU Speed |
|---|---:|:---:|---:|---:|---:|
| `nassimjp/whisper-v1-pashto-turbo` (809M) | ~1.54 GiB | No | 16.79% | 6.78% | 1.1× RT |
| **TakTak (`taktak-ps.tzf.gz`, 64M INT4)** | **34.15 MiB** | **Yes (320 ms)** | **17.12%** | **6.92%** | **113.2× RT** |
| `hf-audio/omniasr-ctc-1b-v2` (Meta, 976M) | ~1.86 GiB | No | 22.66% | 7.75% | 3.4× RT |
| `mibarhim/whisper-small-pashto` (244M) | ~461 MiB | No | 25.53% | 10.68% | 2.6× RT |
| `Nasimbahar/pashto-ghag-whisper-medium` (769M) | ~1.46 GiB | No | 26.11% | 15.38% | 1.1× RT |
| `uzair0/Katib-ASR` (Whisper Large v3, 1.55B) | ~2.95 GiB | No | 28.68% | 10.27% | 0.6× RT |
| `hf-audio/omniasr-ctc-300m-v2` (Meta, 300M) | ~600 MiB | No | 33.63% | 11.27% | 8.9× RT |
| `ihanif/wav2vec2-xls-r-300m-pashto` (315M) | ~602 MiB | No | 55.57% | 20.57% | 8.4× RT |
| `openai/whisper-large-v3` (zero-shot, 1.55B) | ~2.95 GiB | No | 78.06% | 28.31% | 0.6× RT |
| `openai/whisper-tiny` (zero-shot, 39M) | ~75 MiB | No | 136.16% | 130.34% | 13.7× RT |

Among models under 500 MB (and among streaming CPU models of any size), TakTak leads by a wide margin. Even against 1.5–3 GB GPU models, it beats `Katib-ASR`, `Pashto Ghag`, and Meta's 1B `OmniASR` on all six test sets, and lands within 0.33 WER points of the strongest 809M Whisper Turbo fine-tune while running **~103× faster on CPU** at 1/46th the size. On Southern (16.0% vs 17.4%) and Northern (12.8% vs 14.0%) Pashto field recordings, TakTak beats Whisper Turbo outright.

On two newer CC0 test sets, TakTak reaches **14.38% Norm WER / 5.81% CER** on official speaker-disjoint Common Voice 28.0 (`test_cv28`, 2,014 clips, 136.9× RT) and **34.46% Norm WER / 18.04% CER** on long-form (~66 second average) Common Voice Spontaneous Speech 6.0 monologues (`test_cv_spontaneous_clean`, 85 clips across 12 unseen speakers, 77.0× RT).

![Per-Dialect and Domain WER](docs/charts/by_dialect_wer.png)

For full per-dialect tables, strict vs normalized scoring rules, INT4 QAT checks, and dataset audits, see [docs/benchmarks.md](docs/benchmarks.md).

### Run the CPU evaluation

The full evaluation also needs `jiwer`, `soundfile` and your own local copies of the benchmark audio and manifests. The [quickstart](#quickstart) skips these downloads.

```bash
uv pip install --python .venv/bin/python jiwer soundfile
.venv/bin/python scripts/eval_tzf.py \
  --model models/taktak-ps.tzf.gz --lang ps --beam 4 --threads 4 \
  --out-json results/ps_tinyasr_v3_eval.json \
  data/manifests/test_fleurs.jsonl \
  data/manifests/test_cv22_clean.jsonl \
  data/manifests/test_cv26.jsonl \
  data/manifests/test_cv28.jsonl \
  data/manifests/test_omni_pbt.jsonl \
  data/manifests/test_omni_pbu.jsonl \
  data/manifests/test_omni_pst.jsonl \
  data/manifests/test_cv_spontaneous_clean.jsonl
```

## Limitations

The model spells spoken numbers out as words, which bumps up WER on references containing ASCII digits. On digit-free FLEURS clips, Norm WER is 28.8% instead of 30.0%. Pashto also has five distinct *yeh* characters (`ی / ي / ې / ۍ / ئ`). Training keeps all five intact, and Strict WER scores exact *yeh* spelling (23.4% across the six core sets, 20.2% on CV28).

Informal, noisy, or heavily accented long-form speech is still harder than clean read sentences (34.6% Norm WER on 66-second spontaneous monologues vs 9.3–17.3% on read and field recordings).

## License and provenance

`taktak-ps.tzf.gz` (`34.15 MiB`, `sha256: aef2090245b03486599f34aa9f9177ba217b4c1504e645b707dab74cf4dcdef7`) is released under **Apache-2.0**, matching its base weights:

- Base model: [TelegramMessenger/TinyASR](https://huggingface.co/TelegramMessenger/TinyASR) `fa` float32 checkpoint (Apache-2.0; upstream pretraining credits YODAS v3, CC BY 3.0).
- Training corpora (351.6 hours): official Mozilla Data Collective [Common Voice Scripted Speech 28.0 - Pashto](https://mozilladatacollective.com/datasets/cmxnwyrtq00hl06mnd2vqupqy) (CC0-1.0, 298.1h across 1,606 balanced speakers, strictly speaker-disjoint from all CV22 and CV28 eval splits), official Mozilla Data Collective [Common Voice Spontaneous Speech 6.0 - Pashto](https://mozilladatacollective.com/datasets/cmxnwwv3n00he06mn3uug53ec) (CC0-1.0, 27.5h), [Meta Omnilingual ASR Corpus](https://huggingface.co/datasets/facebook/omnilingual-asr-corpus) (CC BY 4.0, 17.8h), and [Google FLEURS](https://huggingface.co/datasets/google/fleurs) (CC BY 4.0, 8.2h).
- Common Voice condition: do not attempt to identify speakers from the audio or model.

## More documentation

- [docs/benchmarks.md](docs/benchmarks.md): full per-benchmark tables, scoring rules, QAT vs pre-QAT checks, and dataset audits.
- [docs/training.md](docs/training.md): why naive cross-lingual fine-tuning collapses the encoder, the v1/v2/v3 training recipes, reproduction commands, and Dari zero-shot notes.
- [docs/rust_speed_experiment.md](docs/rust_speed_experiment.md): how we profiled `tinyasr`, fixed a redundant double-encoder bug, added x86-64 AVX-512 activations/FMA GEMM and batched VAD, and benchmarked Rust (`113× RT` 4-thread / `575–663× RT` 16-core batch) against Blood.
