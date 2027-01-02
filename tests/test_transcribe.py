"""Exercise the CLI in a disposable checkout with a tiny stand-in for the Rust decoder."""

import gzip
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path


class TranscribeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.temp = self.root / "tmp"
        self.cli = self.root / "scripts/transcribe.py"
        self.model = self.root / "models/taktak-ps.tzf.gz"
        self.decoder = self.root / "tools/tinyasr-eval/target/release/tinyasr-eval"
        self.vad = self.root / "upstream/tinyasr/models/silero_vad.onnx"
        self.temp.mkdir()
        for path in (self.cli, self.model, self.decoder, self.vad):
            path.parent.mkdir(parents=True)
        shutil.copyfile(Path(__file__).resolve().parents[1] / "scripts/transcribe.py", self.cli)
        self.model.write_bytes(gzip.compress(b"speech model"))
        self.vad.touch()
        self.decoder.write_text("#!/bin/sh\nexit 7\n")
        self.decoder.chmod(0o700)
        with wave.open(str(self.root / "speech.wav"), "wb") as recording:
            recording.setparams((1, 2, 16000, 0, "NONE", ""))
            recording.writeframes(bytes(32000))

    def invoke(self, *args, no_site=False):
        path = os.pathsep.join((str(self.decoder.parent), os.environ["PATH"]))
        result = subprocess.run(
            [sys.executable, "-I", *(["-S"] if no_site else []), self.cli, *args],
            cwd=self.root, env=dict(os.environ, TMPDIR=str(self.temp), PATH=path),
            capture_output=True, text=True, timeout=15, check=False,
        )
        self.assertNotIn("Traceback", result.stderr)
        self.assertEqual(list(self.temp.rglob("*.tzf")), [])
        return result

    def test_missing_installation_files(self):
        for path, error in ((self.model, "Missing speech model"), (self.decoder, "Missing decoder"),
                            (self.vad, "Missing voice detector")):
            with self.subTest(path=path):
                backup = path.rename(path.with_suffix(".missing"))
                result = self.invoke("speech.wav")
                backup.rename(path)
                self.assertNotEqual(result.returncode, 0)
                for hint in (error, path.name, "bash scripts/setup.sh"):
                    self.assertIn(hint, result.stderr)

    def test_missing_dependencies_and_help(self):
        result = self.invoke("speech.wav", no_site=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(".venv/bin/python", result.stderr)
        self.assertIn("bash scripts/setup.sh", result.stderr)
        self.assertEqual(self.invoke("--help", no_site=True).returncode, 0)

    def test_missing_or_unreadable_audio(self):
        (self.root / "bad.wav").write_bytes(b"not audio")
        (self.root / "picture.ppm").write_bytes(b"P6\n1 1\n255\nabc")
        for path in ("missing.wav", "bad.wav", "picture.ppm"):
            result = self.invoke(path)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn(path, result.stderr)

    def test_non_executable_decoder(self):
        self.decoder.chmod(0o600)
        result = self.invoke("speech.wav")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("permissions", result.stderr)

    def test_truncated_weights_are_cleaned_up(self):
        self.model.write_bytes(self.model.read_bytes()[:-2])
        result = self.invoke("speech.wav")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(self.model.name, result.stderr)

    def test_failed_or_invalid_decoder(self):
        result = self.invoke("speech.wav")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("decoder stopped", result.stderr)
        self.assertEqual(result.stdout, "")
        for response in ("invalid", "{}"):
            self.decoder.write_text(
                "#!/usr/bin/env python3\nimport sys\nsys.stdin.buffer.read(64004)\n"
                f"print({response!r})\n"
            )
            result = self.invoke("speech.wav")
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Invalid decoder response", result.stderr)
            self.assertEqual(result.stdout, "")

    def test_success_and_failure_after_last_result(self):
        self.decoder.write_text("""#!/usr/bin/env python3
import json, struct, sys
from pathlib import Path
assert Path(sys.argv[1]).read_bytes() == b"speech model"
while header := sys.stdin.buffer.read(4):
    n, = struct.unpack("<I", header)
    assert len(sys.stdin.buffer.read(n * 4)) == 64000
    print(json.dumps(dict(audio_s=1, elapsed_s=0.1, text="پښتو")), flush=True)
""")
        result = self.invoke("speech.wav", "speech.wav")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "=== speech.wav (1.0s, 10.0x RT) ===\nپښتو\n" * 2)
        raw = self.root / "raw.tzf"
        raw.write_bytes(b"speech model")
        result = self.invoke("--bin", self.decoder.name, "--model", raw, "speech.wav")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(raw.read_bytes(), b"speech model")
        self.decoder.write_text(self.decoder.read_text() + "sys.exit(9)\n")
        result = self.invoke("speech.wav")
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("9", result.stderr)
