"""Test the optional reference judge with synthetic responses and no network."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import leaderboard
import propose_spans


class JudgeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.ref = root / "refs.jsonl"
        self.text = "Take metformin five milligrams."
        self.ref.write_text(json.dumps(dict(dataset="clinic", id="1", language="en", reference=self.text)))
        self.pred = root / "model.jsonl"
        self.pred.write_text(json.dumps(dict(dataset="clinic", id="1", status="ok",
                                             prediction="Take metformin fifty milligrams.")))
        self.args = [str(self.ref), str(root / "receipts")]
        self.approved = root / "approved.jsonl"
        self.review = ["review", *self.args, "--reviewer", "reviewer-1", "--out", str(self.approved)]
        self.enterContext(redirect_stderr(io.StringIO()))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.call = self.enterContext(patch.object(propose_spans, "call"))

    def propose(self):
        mentions = [dict(name="metformin", evidence=self.text,
                         attributes=[dict(text="five milligrams", category="dose")]),
                    dict(name="invented", evidence=self.text, attributes=[])]
        self.call.return_value = json.dumps({"choices": [{"message": {"content": json.dumps({"mentions": mentions})}}]})
        propose_spans.main(["propose", *self.args, "--model", "demo", "--base-url", "http://127.0.0.1:8000/v1"])
        self.call.assert_called_once_with("http://127.0.0.1:8000/v1", "demo", self.text)

    def test_only_verified_and_accepted_quotes_change_term_counts(self):
        self.propose()
        propose_spans.main(["check", *self.args])
        result = json.loads(self.output.getvalue())
        self.assertIsNotNone(result["candidates"][1]["grounding_issue"])
        with patch("builtins.input", return_value="y") as prompt:
            propose_spans.main(self.review)
            prompt.assert_called_once()
        self.assertIn("Drug names found by the scorer: metformin", self.output.getvalue())
        row = json.loads(self.approved.read_text())
        self.assertEqual([t["category"] for t in row["targets"]], ["drug", "dose"])
        self.assertEqual(row["targets"][0]["origin"], "reviewer-1")
        base = leaderboard.compare([self.ref], {"A": self.pred})
        scored = leaderboard.compare([self.ref], {"A": self.pred}, self.approved)
        self.assertEqual(scored.split("\n\n")[0], base)
        self.assertIn("| A | drug | 1 | 1 |", scored)
        self.assertIn("| A | dose | 0 | 1 |", scored)
        with self.assertRaises(ValueError):
            propose_spans.main(self.review)
        self.ref.write_text(self.ref.read_text().replace("five", "ten"))
        with self.assertRaises(ValueError):
            leaderboard.compare([self.ref], {"A": self.pred}, self.approved)
        self.call.assert_called_once()

    def test_fenced_json_reply_is_accepted(self):
        reply = "```json\n" + json.dumps({"mentions": []}) + "\n```"
        self.assertEqual(propose_spans.message_json(reply), {"mentions": []})
        self.assertEqual(propose_spans.message_json(' {"mentions": []} '), {"mentions": []})

    def test_no_default_approval(self):
        self.propose()
        with patch("builtins.input", return_value=""), self.assertRaises(SystemExit):
            propose_spans.main(self.review)
        self.assertFalse(self.approved.exists())

    def test_remote_http_is_refused_before_reference_submission(self):
        with self.assertRaises(SystemExit):
            propose_spans.main(["propose", *self.args, "--model", "demo", "--base-url", "http://example.org/v1"])
        self.call.assert_not_called()
