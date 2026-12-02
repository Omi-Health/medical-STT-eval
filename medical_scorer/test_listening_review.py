import json
from pathlib import Path
import tempfile
import unittest

import listening_review as review
import reference_board


class ListeningTests(unittest.TestCase):
    def test_unheard_identity_excluded_on_all_outputs_and_only_at_that_occurrence(self):
        row = reference_board.annotate(
            dict(
                dataset="clinic",
                id="x",
                language="en",
                reference="Ibuprofen today and ibuprofen tomorrow with insulin 5 units.",
            )
        )
        edit = dict(
            start=0, end=9, quote="Ibuprofen", action="exclude", basis="audio unclear"
        )
        key = ("clinic", "x")
        frozen = {key: review.freeze_row(row, [edit])}
        board = {"rows": [row]}
        for hyp in (
            "Ibuprofen today and ibuprofen tomorrow with insulin 5 units.",
            "Metformin today and ibuprofen tomorrow with insulin 5 units.",
            "Today and ibuprofen tomorrow with insulin 5 units.",
        ):
            result = review.compare(board, frozen, {key: hyp})["reviewed"]["drug"]
            self.assertEqual(
                (
                    result["excluded"],
                    result["reference"],
                    result["wrong_or_missing"],
                    result["extra"],
                ),
                (1, 2, 0, 0),
            )
        changed = review.compare(
            board,
            frozen,
            {key: "Ibuprofen today and tomorrow with insulin 5 units and clonidine."},
        )
        self.assertEqual(changed["reviewed"]["drug"]["wrong_or_missing"], 1)
        self.assertEqual(changed["reviewed"]["drug"]["extra"], 1)

    def test_correction_is_exact_and_uncertain_insertion_is_local(self):
        row = reference_board.annotate(
            dict(
                dataset="clinic",
                id="x",
                language="en",
                reference="Implanon first. Implanon later. Curious specialist.",
            )
        )
        edits = [
            dict(
                start=0,
                end=8,
                quote="Implanon",
                action="replace",
                replacement="implant",
                basis="audio",
            ),
            dict(start=32, end=39, quote="Curious", action="exclude", basis="audio"),
        ]
        self.assertRaises(ValueError, review.freeze_row, row, [dict(edits[0], start=1)])
        pos = row["reference"].index("Curious")
        edits[1].update(start=pos, end=pos + 7)
        text, masks = review.freeze_row(row, edits)
        self.assertTrue(text.startswith("implant first. Implanon later."))
        pred = "Implanon first. Implanon later. Pulmonary specialist."
        c = review.operation_counts(text, pred, row, masks)
        self.assertEqual(c["drug_extra"], 1)

    def test_reject_stale_edition_and_source_revision(self):
        row = reference_board.annotate(
            dict(
                dataset="sample",
                id="a",
                language="en",
                reference="Metformin.",
                source_revision="edition-a",
            )
        )
        board = {"board_sha256": "pinned", "rows": [row]}
        record = dict(
            dataset="sample",
            id="a",
            source_revision="edition-b",
            reference_sha256=row["reference_sha256"],
            edits=[],
        )
        data = {"schema": "medical-listening/1", "version": "1", "records": [record]}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "listening.json"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "source revision"):
                review.load_reviews(board, [path])
            record["source_revision"] = "edition-a"
            data["board_sha256"] = "another"
            path.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "another board"):
                review.load_reviews(board, [path])

    def test_review_queue_includes_insertions_and_binding_changes(self):
        row = reference_board.annotate(
            dict(
                dataset="clinic",
                id="x",
                language="en",
                reference="Metformin 5 mg and lisinopril 10 mg.",
            )
        )
        flags = review.flags(row, "Metformin 10 mg and lisinopril 5 mg and insulin.")
        self.assertIn(("drug", "whole_record", -1), flags)
        self.assertIn(("drug_bound_dose", "whole_record", -1), flags)
        self.assertTrue(any(lane == "dose" for lane, _, _ in flags))


if __name__ == "__main__":
    unittest.main()
