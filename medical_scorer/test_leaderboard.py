from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import reference_board as rb

import leaderboard as lb


class LeaderboardTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ref = {"dataset": "clinic", "id": "1", "language": "en",
                    "reference": "Take metformin five milligrams."}
        self.pred = {"dataset": "clinic", "id": "1", "status": "ok",
                     "prediction": "Take metformin fifty milligrams."}

    def save(self, name, rows):
        path = self.root / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def test_aggregate_counts_across_datasets_and_detect_wrong_dose(self):
        second = dict(self.ref, dataset="other", reference="No chest pain today.")
        extra = dict(self.pred, dataset="other", prediction=second["reference"])
        refs = self.save("refs", [self.ref, second])
        preds = self.save("preds", [extra, self.pred])
        result = lb.compare([refs], {"Demo": preds})
        self.assertIn("| 1 | Demo | 12.50% | 0.00% | 0.00% | 100.00% |", result)

    def test_incomplete_invalid_and_duplicate_models_cannot_rank(self):
        refs = self.save("refs", [self.ref])
        for rows in ([], [dict(self.pred, status="failed")], [self.pred, self.pred]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                lb.compare([refs], {"Model": self.save("test", rows)})

    def test_saved_board_reuses_reviewed_terms_without_extracting_again(self):
        refs = self.save("refs", [dict(self.ref, target_terms=["metformin"])])
        preds = self.save("preds", [self.pred])
        saved = self.save("board.json", [rb.prepare([refs])])
        expected = lb.compare([refs], {"Demo": preds}, show_targets=True)
        refs.unlink()
        with patch.object(rb, "prepare", side_effect=AssertionError("must use saved terms")), redirect_stdout(io.StringIO()) as out:
            lb.main(["--board", str(saved), f"Demo={preds}"])
        self.assertEqual(out.getvalue().strip(), expected)
        self.assertIn("| Demo | medical_term | 1 | 1 |", expected)

    def test_changed_board_and_conflicting_options_cannot_score(self):
        refs = self.save("refs", [self.ref])
        preds = self.save("preds", [self.pred])
        original = rb.prepare([refs])
        original["rows"][0]["reference"] = "Changed after preparation."
        saved = self.save("board.json", [original])
        for options in ([], ["--annotations", "other.jsonl"], ["--audio-manifest"]):
            with self.subTest(options=options), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                lb.main(["--board", str(saved), f"Demo={preds}", *options])

    def test_shared_rank_exact_fractions_and_empty_denominators(self):
        def row(num, den):
            counts = {field: 0 for metric in lb.METRICS for field in metric[1:]}
            return dict(counts, word_edits=num, word_reference=den)
        table = lb.leaderboard({"B": row(1, 5), "A": row(2, 10), "C": row(1, 4), "D": row(0, 0)})
        self.assertIn("| 1 | A | 20.00% | n/a |", table)
        self.assertIn("| 1 | B | 20.00% |", table)
        self.assertIn("| 3 | C | 25.00% |", table)
        self.assertIn("| n/a | D | n/a |", table)

    def test_medals_rank_each_metric_independently_and_skip_missing_values(self):
        def row(wer, medical):
            counts = {key: 0 for m in lb.METRICS for key in m[1:]}
            return dict(counts, word_edits=wer, word_reference=100,
                        medical_edits=medical, medical_reference=100, returned=1, expected=1)
        models = {"A": row(1, 4), "B": row(1, 2), "C": row(2, 3), "D": row(3, 1)}
        table = lb.leaderboard(models, coverage=True, medals=True)
        self.assertIn("| 1 | A | 🥇 1.00% | 4.00% | n/a | n/a | 1/1 |", table)
        self.assertIn("| 1 | B | 🥇 1.00% | 🥈 2.00% |", table)
        self.assertIn("| 3 | C | 🥉 2.00% | 🥉 3.00% |", table)
        self.assertIn("| 4 | D | 3.00% | 🥇 1.00% |", table)

    def test_medals_use_exact_fractions_before_rounding(self):
        rows = [["A", "", "1/5"], ["B", "", "2/10"], ["C", "", "3/20"], ["D", "", "0/0"]]
        rates = [[lb.rate({"e": n, "d": d}, ("error", "e", "d"))]
                 for n, d in [(1, 5), (2, 10), (3, 20), (0, 0)]]
        lb.add_metric_medals(rows, rates)
        self.assertEqual([r[2] for r in rows], ["🥈 1/5", "🥈 2/10", "🥇 3/20", "0/0"])

    def test_wer_drives_ranking_even_when_medical_order_is_reversed(self):
        def row(wer, medical):
            counts = {field: 0 for metric in lb.METRICS for field in metric[1:]}
            return dict(counts, word_edits=wer, word_reference=100,
                        medical_edits=medical, medical_reference=10)
        table = lb.leaderboard({"A": row(9, 0), "B": row(8, 2)})
        self.assertIn("| Rank | Model | WER | M-WER |", table)
        self.assertIn("| 1 | B | 8.00% | 20.00% |", table)

    def test_audio_manifest_uses_local_path_and_omits_references(self):
        audio = self.root / "visit.wav"
        audio.write_bytes(b"example")
        row = dict(self.ref, audio=audio.name, scenario="conversation", notes="private")
        item = json.loads(lb.audio_manifest(self.save("refs", [row])))
        self.assertEqual(item, {"id": "1", "dataset": "clinic", "audio": str(audio.resolve()),
                                "wire_sha256": hashlib.sha256(b"example").hexdigest(),
                                "scenario": "conversation"})
        with self.assertRaises(ValueError):
            lb.audio_manifest(self.save("duplicate", [row, row]))
        with self.assertRaises(ValueError):
            lb.audio_manifest(self.save("bad", [dict(row, reference=None)]))
