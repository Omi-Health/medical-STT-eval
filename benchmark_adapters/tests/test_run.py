"""Exercise the quickstart without downloading recordings or contacting speech APIs."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import wave

from benchmark_adapters import run


class RunnerTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "out"
        self.reference = "Take metformin five milligrams."
        self.audio = self.root / "one.wav"
        with wave.open(str(self.audio), "wb") as wav:
            wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            wav.writeframes(b"\0\0" * 1600)
        self.row = dict(dataset="clinic", id="1", language="en", audio=self.audio.name,
                        reference=self.reference, target_terms=["metformin"])
        self.refs = self.root / "refs.jsonl"
        self.refs.write_text(json.dumps(self.row) + "\n")
        self.env = self.root / ".env"
        self.env.write_text("OMI_API_KEY=example\nDEEPGRAM_API_KEY=another\nUNRELATED=blocked\n")
        self.args = ["--refs", str(self.refs), "--out", str(self.out)]
        self.enterContext(patch.dict(os.environ, {"PATH": os.getenv("PATH", "")}, clear=True))
        self.capture = self.enterContext(patch("benchmark_adapters.__main__.capture", side_effect=self.reply))
        self.enterContext(redirect_stderr(io.StringIO()))
        self.enterContext(redirect_stdout(io.StringIO()))

    def reply(self, vendor, cfg, data, store, edition, env):
        self.assertEqual(data, self.audio.read_bytes())
        return dict(status="ok", text=self.reference if vendor == "omi" else "Take metoprolol five milligrams.",
                    reported={}, wire_sha256="example", recipe_sha256="example")

    def test_local_prepare_and_capture(self):
        run.main(self.args)
        self.capture.assert_not_called()
        self.assertNotIn("reference", json.loads((self.out / "files.jsonl").read_text()))
        self.assertEqual(run.rb.load_board(self.out / "board.json")["rows"][0]["reference"], self.reference)
        os.environ["OMI_API_KEY"] = "shell"
        run.main(self.args + ["--env-file", str(self.env), "--vendors", "omi", "deepgram", "--terms"])
        self.assertEqual(os.environ["OMI_API_KEY"], "shell")
        self.assertEqual(os.environ["DEEPGRAM_API_KEY"], "another")
        self.assertNotIn("UNRELATED", os.environ)
        self.assertEqual(self.capture.call_count, 2)
        table = (self.out / "leaderboard.md").read_text()
        self.assertIn("| 1 | omi | 0.00% |", table)
        self.assertIn("| deepgram | medical_term | 0 | 1 |", table)
        self.assertNotIn("another", (self.out / "run.json").read_text())

    def test_preflight_prevents_partial_spend(self):
        for vendors in [["omi", "openai"], ["omi", "omi"], ["omi", "deepgram", "--mode", "live", "--limit", "0"]]:
            with self.assertRaises(SystemExit):
                run.main(self.args + ["--env-file", str(self.env), "--vendors", *vendors])
        os.environ["SONIOX_API_KEY"] = "example"
        with self.assertRaises(SystemExit):
            run.main(self.args + ["--vendors", "omi", "soniox", "--mode", "dictation"])
        self.capture.assert_not_called()

    def test_never_overwrite_an_input_with_provider_output(self):
        supplied = self.root / "omi.jsonl"
        supplied.write_bytes(self.refs.read_bytes())
        with self.assertRaises(SystemExit):
            run.main(["--refs", str(supplied), "--out", str(self.root), "--env-file", str(self.env),
                      "--vendors", "omi"])
        self.capture.assert_not_called()
        self.assertEqual(supplied.read_bytes(), self.refs.read_bytes())

    def test_mode_and_folder_isolation(self):
        opts = self.args + ["--env-file", str(self.env), "--vendors", "omi"]
        run.main(opts + ["--mode", "dictation"])
        self.assertEqual(self.capture.call_args.args[1]["parameters"]["dictation"], "formatted")
        with self.assertRaises(SystemExit):
            run.main(opts)
        self.assertEqual(self.capture.call_count, 1)

    def test_public_loaders_match_audio_by_id(self):
        for name, dataset in run.DATASETS.items():
            first = dict(self.row, dataset=dataset)
            second = dict(first, id="2")
            audio = dict(dataset=dataset, id="2", audio=str(self.audio), scenario="conversation",
                         reference_form="spoken")
            with self.subTest(dataset=dataset), patch.object(run, "source", side_effect=[[first, second], [audio]]) as load:
                rows = run.public_rows(name, self.out, 1, "pinned")
                self.assertEqual([r["id"] for r in rows], ["2"])
                self.assertEqual(load.call_args.args[-2:], ("--limit", 1))
                self.assertTrue((run.SCORER / "sources" / load.call_args_list[0].args[0]).is_file())
            with patch.object(run, "source", side_effect=[[first], [audio]]), self.assertRaises(ValueError):
                run.public_rows(name, self.out, 1, "pinned")

    def test_missing_or_wrong_audio_fails_before_capture(self):
        self.audio.write_bytes(b"invalid")
        with self.assertRaises(SystemExit):
            run.main(self.args + ["--env-file", str(self.env), "--vendors", "omi"])
        self.capture.assert_not_called()

    def test_all_documented_providers_load_recipes_without_network(self):
        from dotenv import dotenv_values
        from benchmark_adapters.settings import TEMPLATE
        env = {k: "key" for k in dotenv_values(TEMPLATE)}
        env.update(VERTEX_EVAL_PROJECT="demo-project", OMI_EVAL_HOST="api.us.omi.health", GOOGLE_EVAL_REGION="us",
                   AZURE_FOUNDRY_SPEECH_ENDPOINT="https://test.services.ai.azure.com",
                   AZURE_FOUNDRY_SPEECH_ENDPOINT_2="https://test.services.ai.azure.com")
        with patch.dict(os.environ, env), patch.object(run.shutil, "which", return_value="ffmpeg"):
            run.preflight(sorted(run.VENDORS), "batch", False)
            run.preflight(sorted(run.VENDORS - {"gemini"}), "live", False)
            run.preflight(["omi", "deepgram", "openai", "elevenlabs"], "batch", True)
        self.capture.assert_not_called()
