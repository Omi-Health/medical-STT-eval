"""Replay redacted success receipts and common failures without credentials or audio."""

import json
from pathlib import Path
import unittest
from unittest.mock import Mock
from benchmark_adapters.core import provider

FIXTURES = Path(__file__).parent / "fixtures/file_responses.json"


class RecordedResponses(unittest.TestCase):
    def test_file_transports(self):
        for name, item in json.loads(FIXTURES.read_text()).items():
            with self.subTest(name=name):
                arc = Mock()
                arc.body.side_effect = item["bodies"].__getitem__
                result, identity = provider(name).extract(item["config"], arc)
                self.assertEqual(result, "Example text.")
                self.assertIsInstance(identity, dict)

    def test_reported_model_disagreement(self):
        arc = Mock()
        arc.body.return_value = {"text": "A", "model": "some-other-model"}
        for name in ("reson8", "mistral", "openai"):
            with self.subTest(name=name), self.assertRaisesRegex(
                ValueError, "model mismatch"
            ):
                provider(name).extract({"model": "expected"}, arc)
