"""Exercise setup failures without network access or an existing installation."""

import gzip
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import prepare_runtime as setup


class SetupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.vad = self.root / "models/vad.onnx"
        self.archive = self.root / "vad.onnx.gz"
        self.archive.write_bytes(gzip.compress(b"voice detector"))
        self.digest = hashlib.sha256(b"voice detector").hexdigest()
        self.command = self.enterContext(patch.object(setup.subprocess, "run", side_effect=AssertionError))

    def test_verified_files_can_be_reused_without_downloading(self):
        setup.prepare_file(self.vad, self.digest, compressed=self.archive)
        self.archive.unlink()
        setup.prepare_file(self.vad, self.digest)
        self.assertEqual(self.vad.read_bytes(), b"voice detector")
        self.command.assert_not_called()

    def test_bad_download_never_becomes_an_installed_file(self):
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            setup.prepare_file(self.vad, "wrong", compressed=self.archive)
        self.assertEqual(list(self.vad.parent.iterdir()), [])

    def test_existing_weights_and_edited_sources_are_preserved(self):
        model = self.root / "custom.tzf.gz"
        model.write_bytes(b"custom weights")
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            setup.prepare_file(model, self.digest)
        self.assertEqual(model.read_bytes(), b"custom weights")
        manifest = self.root / "Cargo.toml"
        manifest.write_text("custom source")
        with self.assertRaisesRegex(ValueError, "Unexpected TinyASR"):
            setup.prepare_sources(self.root)
        self.assertEqual(manifest.read_text(), "custom source")

    def test_wrong_project_and_redirected_download_directory_are_rejected(self):
        with patch.object(setup, "ROOT", self.root):
            with self.assertRaisesRegex(ValueError, "TakTak checkout"):
                setup.main()
            (self.root / "scripts").mkdir()
            (self.root / "scripts/normalize_pashto.py").touch()
            (self.root / "models").symlink_to(self.root / "elsewhere")
            with self.assertRaisesRegex(ValueError, "symlink"):
                setup.main()
            self.assertFalse((self.root / "elsewhere").exists())
