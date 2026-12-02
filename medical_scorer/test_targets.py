import unittest
from targets import score


class Targets(unittest.TestCase):
    def test_offsets_and_token_retention(self):
        ref = "Possible chest pain today"
        target = [{"start": 9, "end": 19, "text": "chest pain", "category": "symptom"}]
        for hyp, n in (
            ("Possible CHEST pain.", 0),
            ("chest-pain", 1),
            ("chest", 1),
            ("possible chest and pain today", 1),
            ("", 1),
            ("new chest pain today", 0),
        ):
            with self.subTest(hyp=hyp):
                self.assertEqual(score(ref, hyp, target)[0]["target_edited"], n)
        for bad in (
            dict(start=1),
            dict(start=10, text="hest pain"),
            dict(text="chest ache"),
            dict(category=""),
            dict(end=99),
        ):
            with self.assertRaises(ValueError):
                score(ref, ref, [dict(target[0], **bad)])
        with self.assertRaises(ValueError):
            score(ref, ref, target + target)
        self.assertEqual(score(ref, "", [])[0]["target_reference"], 0)
