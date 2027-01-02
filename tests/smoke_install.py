"""Download one public FLEURS clip, then check the installed CLI under network denial."""

import argparse
import errno
import hashlib
import io
import socket
import subprocess
import sys
import tarfile
import tempfile
import wave
from pathlib import Path

# Google FLEURS (CC BY 4.0), https://huggingface.co/datasets/google/fleurs
REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
URL = f"https://huggingface.co/datasets/google/fleurs/resolve/{REVISION}/data/ps_af/audio/test.tar.gz"
MEMBER = "test/10028053550853694246.wav"
SHA256 = "a292a4e7e7126c921f829cadc8967c8d770f089ca4a3f007ca083aa4bea7fc4d"


def fetch(path: Path) -> None:
    # Only read the archive prefix. Never extract paths from the tar into the checkout.
    prefix = subprocess.check_output([
        "curl", "-fsSL", "--retry", "4", "--range", "0-2097151", "--max-filesize", "2097152", URL,
    ], timeout=120)
    with tarfile.open(fileobj=io.BytesIO(prefix), mode="r|gz") as archive:
        member = next(m for m in archive if m.isfile())
        if member.name != MEMBER or member.size != 937018:
            raise SystemExit("Unexpected FLEURS archive contents.")
        data = archive.extractfile(member).read()
    if hashlib.sha256(data).hexdigest() != SHA256:
        raise SystemExit("Unexpected FLEURS recording checksum.")
    with path.open("xb") as f:
        f.write(data)


def require_offline() -> None:
    # An ordinary closed local port would return ECONNREFUSED, which must fail.
    try:
        with socket.socket() as probe:
            code = probe.connect_ex(("127.0.0.1", 9))
    except OSError as exc:
        code = exc.errno
    if code not in (errno.EPERM, errno.EACCES, errno.ENETUNREACH, errno.EHOSTUNREACH):
        raise SystemExit(f"Run under network isolation (loopback probe returned {code}).")


def check(speech: Path, silence: Path) -> None:
    # One process, so the repeat also checks that no state leaks between recordings.
    files = [speech, silence, speech]
    raw = subprocess.check_output(
        [sys.executable, "scripts/transcribe.py", *files], text=True, timeout=90,
    )
    lines = raw.splitlines()
    if len(lines) != 6 or any(not lines[2 * i].startswith(f"=== {path} (") for i, path in enumerate(files)):
        raise SystemExit("Expected three transcript headers and three lines of text.")
    first, quiet, repeat = lines[1::2]
    if sum("\u0600" <= c <= "\u06ff" and c.isalpha() for c in first) < 3 or quiet or first != repeat:
        raise SystemExit("Expected Pashto speech, empty silence and the same transcript again.")
    print("Offline Pashto speech, silence and repeat passed.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true", help="Download the test recording and exit")
    parser.add_argument("speech", type=Path)
    args = parser.parse_args()
    if args.fetch:
        fetch(args.speech)
        return
    require_offline()
    if hashlib.sha256(args.speech.read_bytes()).hexdigest() != SHA256:
        raise SystemExit("Use the pinned recording from --fetch.")
    with tempfile.TemporaryDirectory() as work:
        silence = Path(work) / "silence.wav"
        with wave.open(str(silence), "wb") as audio:
            audio.setparams((1, 2, 16000, 0, "NONE", ""))
            audio.writeframes(bytes(64000))
        check(args.speech, silence)


if __name__ == "__main__":
    main()
