#!/usr/bin/env bash
# Build the Pashto CPU runtime for this machine.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ ! -f scripts/normalize_pashto.py || ! -f patches/tinyasr-x86-speed.patch ]]; then
    echo "Use scripts/setup.sh from a complete TakTak checkout." >&2
    exit 1
fi
for tool in git curl uv rustc cargo; do
    if ! command -v "$tool" >/dev/null; then
        echo "Missing $tool. See the prerequisites in the TakTak README and rerun bash scripts/setup.sh." >&2
        exit 1
    fi
done

python=.venv/bin/python
if [[ ! -e .venv && ! -L .venv ]]; then
    uv venv --python 3.12 .venv
elif [[ -L .venv || ! -x "$python" ]] || ! "$python" -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))'; then
    echo "Please move the existing .venv aside. TakTak needs a local Python 3.12 environment." >&2
    exit 1
fi
uv pip install --python "$python" av==19.2.0 numpy==2.6.0
"$python" scripts/prepare_runtime.py

export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=native}"
cargo build --locked --offline --release --manifest-path tools/tinyasr-eval/Cargo.toml \
    --target-dir tools/tinyasr-eval/target
echo "Ready. Try .venv/bin/python scripts/transcribe.py recording.wav"
