import json
import tempfile
import unittest
from pathlib import Path

from score import score_manifest, score_pair, summary


class ClinicalTests(unittest.TestCase):
    def test_drug_swap_counts_once(self):
        result = score_pair("take warfarin", "take aspirin")
        self.assertEqual((result["drug_wrong"], result["drug_dropped"], result["drug_added"]), (1, 0, 0))

    def test_quantity_and_negation(self):
        result = score_pair("No chest pain. Take metformin five milligrams.", "Chest pain. Take metformin 50 mg.")
        self.assertEqual(result["neg_dropped"], 1)
        self.assertEqual(result["quantity_changed_or_unverifiable"], 1)
        equal = score_pair("Take metformin five milligrams.", "Take metformin 5 mg.")
        self.assertEqual(equal["quantity_changed_or_unverifiable"], 0)

    def test_colon_is_visible(self):
        result = score_pair("Review the colon today", "Review today")
        self.assertEqual(result["medical_dropped"], 1)
        self.assertEqual(result["colon_error_candidates"], 1)

    def test_empty_reference_has_no_fake_word(self):
        counts = score_pair("", "metformin")
        self.assertIsNone(summary(counts)["word_error_pct"])
        self.assertEqual(counts["word_added"], 1)
        self.assertEqual(counts["medical_added"], 1)

    def test_removed_vocabulary_still_counts_as_word_error(self):
        counts = score_pair("pneumonia", "")
        self.assertEqual(counts["word_dropped"], 1)
        self.assertEqual(counts["medical_reference"], 0)

    def test_missing_failed_extra_and_duplicate_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            refs = Path(tmp) / "references"
            preds = Path(tmp) / "predictions"
            refs.write_text(json.dumps(dict(id="a", dataset="fixture", language="en", reference="asthma")))
            good = dict(id="a", prediction="")
            for rows in [[], [dict(good, id="b")], [good, dict(good, id="b")], [good, good],
                         [dict(good, status="error")], [dict(good, prediction=None)]]:
                preds.write_text("\n".join(map(json.dumps, rows)))
                with self.subTest(rows=rows), self.assertRaises(ValueError):
                    score_manifest(refs, preds)
            preds.write_text(json.dumps(good))
            self.assertEqual(score_manifest(refs, preds)["pooled"]["medical_dropped"], 1)


if __name__ == "__main__":
    unittest.main()
