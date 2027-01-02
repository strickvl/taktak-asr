"""Fetch only the pinned TinyASR sources, voice detector and TakTak weights."""

import gzip
import hashlib
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TINYASR = "c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
PATCH = ROOT / "patches/tinyasr-x86-speed.patch"
PATCHED_SHA256 = "19bab31ef317b21310909e9337f034bba417b7ebac52346f9d5ab87cf4fb645c"
VAD_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
MODEL_REVISION = "4b3b4c6e4d80ef6dcb974f72a7adcfc175bf6822"
MODEL_SHA256 = "aef2090245b03486599f34aa9f9177ba217b4c1504e645b707dab74cf4dcdef7"


def check_sources(tree: Path) -> None:
    # Hash names as well as contents so a missing or added module changes the digest.
    digest = hashlib.sha256()
    for path in [tree / "Cargo.toml", *sorted((tree / "src").rglob("*.rs"))]:
        digest.update(path.relative_to(tree).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != PATCHED_SHA256 or (tree / "build.rs").exists():
        raise ValueError(f"Unexpected TinyASR sources in {tree}. Move them aside and rerun setup.")


def prepare_sources(tree: Path) -> None:
    if tree.exists():
        check_sources(tree)
        return
    tree.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tree.parent) as temp:
        stage = Path(temp) / "tinyasr"
        subprocess.run([
            "git", "clone", "--filter=blob:none", "--no-checkout",
            "https://github.com/dkaraush/tinyasr.git", stage,
        ], check=True)
        subprocess.run([
            "git", "sparse-checkout", "set", "--no-cone",
            "/src/", "/Cargo.toml", "/README.md", "/LICENSE", "/models/silero_vad.onnx.gz",
        ], cwd=stage, check=True)
        subprocess.run(["git", "checkout", "--detach", TINYASR], cwd=stage, check=True)
        subprocess.run(["git", "apply", PATCH], cwd=stage, check=True)
        check_sources(stage)
        stage.rename(tree)


def verify(path: Path, expected: str) -> None:
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Move any existing file aside and rerun setup.")


def prepare_file(path: Path, expected: str, *, compressed: Path | None = None) -> None:
    if path.exists():
        verify(path, expected)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        stage = Path(temp) / path.name
        if compressed:
            stage.write_bytes(gzip.decompress(compressed.read_bytes()))
        else:
            url = f"https://huggingface.co/strickvl/taktak-asr/resolve/{MODEL_REVISION}/{path.name}"
            subprocess.run([
                "curl", "-fsSL", "--retry", "4", "--connect-timeout", "20",
                "--max-filesize", "35810029", "--output", stage, url,
            ], check=True)
        verify(stage, expected)
        # Publish only a complete file and never overwrite a concurrent install.
        path.hardlink_to(stage)


def main() -> None:
    if not PATCH.is_file() or not (ROOT / "scripts/normalize_pashto.py").is_file():
        raise ValueError("Use a complete TakTak checkout.")
    tree = ROOT / "third_party/tinyasr"
    vad = ROOT / "upstream/tinyasr/models/silero_vad.onnx"
    model = ROOT / "models/taktak-ps.tzf.gz"
    for path in (tree, vad, model):
        if path.is_symlink() or path.resolve() != path:
            raise ValueError(f"Refusing a symlink in {path}. Use a local TakTak checkout.")
    prepare_sources(tree)
    prepare_file(vad, VAD_SHA256, compressed=tree / "models/silero_vad.onnx.gz")
    prepare_file(model, MODEL_SHA256)


if __name__ == "__main__":
    try:
        main()
    except (OSError, EOFError, ValueError, zlib.error, subprocess.CalledProcessError) as exc:
        sys.exit(f"TakTak setup failed. {exc}")
