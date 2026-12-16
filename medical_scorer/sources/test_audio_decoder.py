"""Decoder selection without Docker or network access."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audio


class DecoderTests(unittest.TestCase):
    def test_auto_prefers_docker_and_falls_back_to_local_ffmpeg(self):
        with patch.object(audio.shutil, "which", return_value="/usr/bin/docker"):
            self.assertEqual(audio.resolve_decoder("auto"), "pinned")
        with patch.object(audio.shutil, "which", return_value=None):
            self.assertEqual(audio.resolve_decoder("auto"), "local")
        self.assertEqual(audio.resolve_decoder("local"), "local")

    def test_cached_wav_reuse_is_strict(self):
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "a.wav"
            wav.write_bytes(b"local decode")
            row = {"wire_sha256": audio.sha256(b"published"), "source_sha256": "src"}
            marker = wav.with_name("a.wav.local")
            self.assertFalse(audio.reusable(wav, row, "local"))
            marker.write_text(json.dumps({"source_sha256": "src", "wav_sha256": audio.sha256(b"local decode")}))
            self.assertTrue(audio.reusable(wav, row, "local"))
            self.assertFalse(audio.reusable(wav, row, "pinned"))
            wav.write_bytes(b"corrupted")
            self.assertFalse(audio.reusable(wav, row, "local"))
            wav.write_bytes(b"published")
            self.assertTrue(audio.reusable(wav, row, "pinned"))


if __name__ == "__main__":
    unittest.main()
