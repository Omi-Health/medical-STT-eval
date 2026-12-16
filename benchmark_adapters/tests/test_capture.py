import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch, Mock

from benchmark_adapters.__main__ import choose, replay
from benchmark_adapters.core import (
    ROOT,
    VENDORS,
    Archive,
    canonical,
    capture,
    condition,
    digest,
    recipe,
)
from benchmark_adapters.compare import layout


class CaptureTests(unittest.TestCase):
    def test_field(self):
        self.assertEqual(
            [condition(x) for x in (None, True, "true", "literal", "formatted")],
            ["standard", "formatted", "formatted", "literal", "formatted"],
        )
        for x in (False, 1, "verbatim", "False", ""):
            with self.assertRaises(ValueError):
                condition(x)

    def test_distinct_wire(self):
        ordinary = recipe("deepgram", "batch", None, {})
        self.assertEqual(ordinary, recipe("deepgram", "batch", "literal", {}))
        self.assertNotEqual(ordinary, recipe("deepgram", "batch", True, {}))
        changed = recipe("deepgram", "batch", True, {})
        self.assertEqual(changed["parameters"]["dictation"], "true")
        self.assertEqual(changed["parameters"]["punctuate"], "true")

    def test_natural_is_explicit(self):
        options = json.loads((ROOT / "recipes/assemblyai.json").read_text())["modes"][
            "batch"
        ]
        row = {"scenario": "natural_dictation"}
        self.assertEqual(choose(row, options, True, None)[0], "standard")
        self.assertEqual(choose(row, options, True, None, True)[0], "natural")

    def test_no_capability_guess(self):
        with self.assertRaises(ValueError):
            recipe("google", "batch", True, {})
        with self.assertRaises(ValueError):
            choose({"scenario": "mystery"}, {}, True, None)

    def test_response_survives_parser_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = recipe("deepgram", "batch", True, {})
            raw = {
                "metadata": {"model_info": {"model": {"name": "wrong-model"}}},
                "results": {"channels": [{"alternatives": [{"transcript": "Five."}]}]},
            }
            resp = Mock(ok=True, content=canonical(raw), status_code=200, headers={})
            with patch("requests.request", return_value=resp) as req:
                for _ in range(2):
                    with self.assertRaisesRegex(ValueError, "Nova-3 Medical"):
                        capture(
                            "deepgram",
                            config,
                            b"audio",
                            tmp,
                            "day",
                            {"DEEPGRAM_API_KEY": "secret"},
                        )
                self.assertEqual(req.call_count, 1)
            receipt = next(Path(tmp).iterdir())
            self.assertEqual(Archive(receipt).body("result"), raw)
            self.assertFalse((receipt / "transcript.json").exists())
            self.assertNotIn(b"secret", (receipt / "request.json").read_bytes())

    def test_formatted_extract_preserves_vendor_line_breaks(self):
        from benchmark_adapters.providers.deepgram import extract

        arc = Mock()
        arc.body.return_value = {
            "results": {
                "channels": [
                    {
                        "alternatives": [
                            {
                                "transcript": "One. Two.",
                                "paragraphs": {"transcript": "\nOne.\n\nTwo."},
                            }
                        ]
                    }
                ]
            }
        }
        self.assertEqual(
            extract({"parameters": {"dictation": "true"}}, arc)[0], "One.\n\nTwo."
        )
        self.assertEqual(extract({"parameters": {}}, arc)[0], "One. Two.")

    def test_layout(self):
        self.assertEqual(
            layout("Assessment:\n\nAll clear.", "Assessment:\n\nAll clear.")[
                "layout_correct"
            ],
            2,
        )
        self.assertEqual(
            layout("Assessment:\n\nAll clear.", "Assessment all clear:\n\n")[
                "layout_correct"
            ],
            0,
        )

    def test_each_json_has_supported_baseline_and_sources(self):
        for p in (ROOT / "recipes").glob("*.json"):
            rec = json.loads(p.read_bytes())
            self.assertIn(rec["vendor"], VENDORS)
            self.assertTrue(rec["sources"])
            for mode, rules in rec["modes"].items():
                for label in ("standard", "literal", "formatted"):
                    self.assertIn(
                        rules[label]["status"],
                        {"native", "prompted", "baseline", "unsupported"},
                    )
                    self.assertIsInstance(rules[label]["override"], dict)

    def test_recorded_deepgram(self):
        from benchmark_adapters.providers.deepgram import extract

        with tempfile.TemporaryDirectory() as tmp:
            import gzip

            arc = Archive(tmp)
            raw = (Path(__file__).parent / "fixtures/deepgram.json").read_bytes()
            arc.put("result.body.gz", gzip.compress(raw))
            self.assertEqual(extract({}, arc)[0], "Example text.")


if __name__ == "__main__":
    unittest.main()
