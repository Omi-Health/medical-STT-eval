import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from coverage_report import score_coverage
from propose_spans import ground
from reference_board import prepare
from sources.tasks import reference_view, task_for


class WorkflowTests(unittest.TestCase):
    def test_numeric_boundary_and_evidence(self):
        text = "Take tirzepatide 25 mg."
        mention = {"name":"tirzepatide", "evidence":text, "attributes":[{"text":"5 mg","category":"dose"}]}
        self.assertIsNotNone(ground(text, mention)[1])
        mention["attributes"][0]["text"] = "25 mg"
        targets, reason = ground(text, mention)
        self.assertIsNone(reason)
        self.assertEqual(text[targets[0]["start"]:targets[0]["end"]], "tirzepatide")
        self.assertIsNotNone(ground(text+" "+text, mention)[1])
        self.assertIsNotNone(ground("Take tirzepatide 0.5 mg.", {**mention,"evidence":"Take tirzepatide 0.5 mg.",
                                "attributes":[{"text":"5 mg","category":"dose"}]})[1])

    def test_reference_forms_and_eka(self):
        row = {"id":"a", "dataset":"med-term-en", "reference":"Assessment:", "reference_spoken":"Assessment colon",
               "targets":[{"start":0, "end":1}], "target_terms":["stale"],"target_terms_spoken":["actual"]}
        literal = reference_view(row, "spoken")
        self.assertEqual(literal["condition"], "literal")
        self.assertEqual(literal["reference_sha256"], hashlib.sha256(b"Assessment colon").hexdigest())
        self.assertNotIn("targets", literal)
        self.assertEqual(literal["target_terms"], ["actual"])
        self.assertEqual(task_for({"dataset":"eka-en","id":"a","recording_context":"narration_entity"})["scenario"],"isolated_term")
        self.assertEqual(task_for({"dataset":"a","id":"a","scenario":"natural_dictation"})["condition"], "standard")
        with self.assertRaises(ValueError): task_for({"dataset":"new","id":"a"})
        with self.assertRaises(ValueError): reference_view({**row,"reference_spoken":None},"spoken")

    def test_accepted_out_of_vocabulary_drug_has_a_visible_denominator(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            ref={"id":"example","dataset":"new","language":"en","reference":"Tirzepatide daily.",
                 "targets":[{"start":0,"end":11,"category":"drug","text":"Tirzepatide"}]}
            (root/"refs").write_text(json.dumps(ref)+"\n")
            pred={"id":"example","dataset":"new","status":"ok","prediction":"Tears appetite daily."}
            (root/"pred").write_text(json.dumps(pred)+"\n")
            score=score_coverage(prepare([root/"refs"]),root/"pred")
            self.assertEqual(score["annotated_spans_by_category"]["drug"], {"reference":1,"edited":1})

    def test_partial_and_failed_dont_rank(self):
        examples = Path(__file__).with_name("examples")
        board = prepare([examples / "references.jsonl", examples / "my-references.jsonl"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "predictions.jsonl"
            records = [json.loads(line) for line in (examples / "combined-predictions.jsonl").read_text().splitlines()]
            records[1] = {**records[1], "status":"failed"}
            path.write_text("\n".join(json.dumps(r) for r in records[:-1]))
            partial = score_coverage(board, path)
            self.assertFalse(partial["rank_eligible"])
            self.assertEqual(partial["coverage"], {"scored":3,"failed":1,"missing":1,"expected":5})
            complete = score_coverage(board, examples / "combined-identity.jsonl")
            self.assertTrue(complete["rank_eligible"])
            self.assertEqual(complete["scored_subset_sha256"],board["board_sha256"])
            path.write_text("")
            empty = score_coverage(board,path)
            self.assertEqual(empty["coverage"]["missing"],5)
            self.assertEqual(empty["coverage"]["scored"],0)
            self.assertNotIn("pooled",empty)


if __name__ == "__main__":
    unittest.main()
