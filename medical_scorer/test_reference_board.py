import json
import tempfile
import unittest
from pathlib import Path

import reference_board as board
import score


class ReferenceBoardTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.ref = {"id": "1", "language": "en", "dataset": "clinic", "reference": "Insulin 5 U 2x daily."}

    def rows(self, name, rows):
        path = self.path / name
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def test_portability_order_seal_and_complete_ranking(self):
        second = dict(self.ref, dataset="public")
        left = board.prepare([self.rows("ref", [self.ref, second])])
        right = board.prepare([self.rows("ref", [second, self.ref])])
        self.assertEqual(left["board_sha256"], right["board_sha256"])
        path = self.path / "board"
        path.write_bytes(board.canonical(left))
        loaded = board.load_board(path)
        preds = [dict(dataset=r["dataset"], id=r["id"], status="ok", prediction="Insulin five units twice daily.") for r in (second, self.ref)]
        result = board.evaluate(loaded, self.rows("pred", preds))
        self.assertEqual(result["pooled"]["bdose_miss"], 0)
        self.assertEqual(result["pooled"]["dose_ref"], 2)
        self.assertEqual(result["pooled"]["medication_quantity_reference"], 2)
        self.assertEqual(result["pooled"]["freq_err"], 0)
        for bad in ([{k:v for k,v in preds[0].items() if k != "status"}, preds[1]], preds[:1], [preds[0]] * 2, [dict(preds[0], status="failed"), preds[1]]):
            with self.assertRaises(ValueError):
                board.evaluate(loaded, self.rows("pred", bad))
        left["rows"][0]["facts"]["medication"]["doses"] = []
        path.write_bytes(board.canonical(left))
        with self.assertRaisesRegex(ValueError, "checksum"):
            board.load_board(path)

    def test_reference_only_labels_and_empty(self):
        ref = dict(self.ref, reference="Testmed or Testmed. Assessment.", target_terms=["Testmed","absent","Assessment"])
        with self.assertRaisesRegex(ValueError, "list of nonempty phrases"):
            board.annotate(dict(ref, target_terms="Testmed"))
        row = board.annotate(ref)
        self.assertEqual([t["text"] for t in row["targets"]], ["Assessment"])
        self.assertEqual({r["reason"] for r in row["source_exclusions"]}, {"ambiguous_repeated_phrase","no_exact_token_occurrence"})
        refs = self.rows("refs", [dict(self.ref, targets=[dict(start=0,end=7,text="Insulin",category="my_drug")])])
        result = board.evaluate(board.prepare([refs]), self.rows("pred", [dict(id="1",dataset="clinic",prediction="",status="empty")]))
        self.assertEqual(result["pooled"]["source_target_my_drug_edited"], 1)
        self.assertEqual(result["pooled"]["empty_predictions"], 1)

    def test_blinded_additions_are_bound_to_exact_reference(self):
        row = dict(self.ref, reference="Testmed helps pain.", target_terms=["pain"])
        refs = self.rows("refs", [row])
        base = board.prepare([refs])
        annotation = dict(dataset=row["dataset"], id=row["id"], reference_sha256=base["rows"][0]["reference_sha256"],
                          targets=[dict(start=0, end=7, text="Testmed", category="drug", origin="panel A")])
        edited = board.prepare([refs], self.rows("review", [annotation]))
        self.assertNotEqual(base["board_sha256"], edited["board_sha256"])
        self.assertEqual(len(edited["rows"][0]["targets"]), 2)
        self.assertEqual(list(board.review_queue(edited))[0]["review_candidates"][0]["reason"],
                         "no_dictionary_drug_in_source_phrase")
        with self.assertRaisesRegex(ValueError, "different reference"):
            board.prepare([refs], self.rows("bad", [dict(annotation, reference_sha256="wrong")]))

    def test_lexicons_have_published_lineage(self):
        root = Path(__file__).parent
        ledger = json.loads((root/"vocabulary_sources.json").read_text())
        for source, target in (("clinical_vocabulary","clinical_vocabulary.json"), ("reviewed_drugs","reviewed_drugs.json")):
            self.assertEqual(set(ledger[source]), set(json.loads((root/target).read_text())))
            self.assertTrue(all(ledger[source].values()))

    def test_shorthand_and_binding(self):
        result = score.score_pair("Insulin 20U.", "Insulin two units.")
        self.assertEqual((result["dose_miss"],result["medication_quantity_wrong_or_missing"]), (1,1))
        row = board.annotate(dict(self.ref, reference="Metformin and lisinopril 5 mg."))
        self.assertEqual(row["facts"]["medication"]["drug_bound_doses"], [("lisinopril","5","mg")])
        for sentence in ["U-100 label.", "Use 2 x 4 dressing.", "Insulin was stopped. Room 5 U.", "Insulin stopped, room 5 U."]:
            self.assertEqual(board.annotate(dict(self.ref,reference=sentence))["facts"]["medication"]["doses"], [])
        a = score.score_pair("Metformin 5 mg and lisinopril 10 mg.", "Metformin 10 mg and lisinopril 5 mg.")
        self.assertEqual(a["bdose_miss"], 2)


if __name__ == "__main__":
    unittest.main()
