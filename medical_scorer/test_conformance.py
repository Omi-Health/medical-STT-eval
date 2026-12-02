"""Authored expectations and independent word-distance checks for the release profile."""

from collections import Counter
from itertools import product
import json
from pathlib import Path
import tempfile
import unittest

import assertions
import clinical_scorer as clinical
import fidelity
from score import score_manifest, score_pair, summary


def oracle(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        row = [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
        prev = row
    return prev[-1]


class Conformance(unittest.TestCase):
    def test_all_short_word_sequences(self):
        strings = [""] + [
            " ".join(x)
            for n in (1, 2, 3)
            for x in product(("cough", "fever"), repeat=n)
        ]
        for ref, hyp in product(strings, repeat=2):
            with self.subTest(ref=ref, hyp=hyp):
                c = summary(score_pair(ref, hyp))
                self.assertEqual(c["word_errors"], oracle(ref.split(), hyp.split()))
                self.assertEqual(
                    c["medical_correct"] + c["medical_wrong"] + c["medical_dropped"],
                    len(ref.split()),
                )
                self.assertEqual(
                    c["medical_correct"] + c["medical_wrong"] + c["medical_added"],
                    len(hyp.split()),
                )
                if ref == hyp:
                    self.assertEqual(c["medical_errors"], 0)

    def test_commands_anatomy(self):
        for ref, hyp, expected in (
            ("Assessment colon chest pain", "Assessment: chest pain", 0),
            ("Assessment colon: chest pain", "Assessment: chest pain", 0),
            ("Resect the ascending colon.", "Resect the ascending.", 1),
            ("The colon is normal.", "It is normal.", 1),
            ("Plan colon cancer screening.", "Plan cancer screening.", 1),
            ("History: colon cancer.", "History: cancer.", 1),
            ("The colon: normal.", "The colon normal.", 0),
        ):
            with self.subTest(ref=ref):
                self.assertEqual(
                    summary(score_pair(ref, hyp, dictated_punctuation=True))[
                        "medical_errors"
                    ],
                    expected,
                )
        c = score_pair(
            "Example colon no fever", "Example: no fever", dictated_punctuation=True
        )
        self.assertEqual(c["dictation_colon_reference_ambiguous"], 1)
        self.assertEqual(
            score_pair("colon", "", dictated_punctuation=False)["medical_dropped"], 1
        )

    def test_vitals_and_collisions(self):
        cases = [
            (
                "Blood pressure 120/80, heart rate 92, oxygen saturation 96%",
                "BP 120/80, HR 92, O2 sat 96%",
                0,
            ),
            ("heart rate 82 bpm", "HR 82 bpm", 0),
            ("dermal naevus", "dermal nevus", 0),
            ("dermal nevus", "thermal neuro", 2),
            ("take apixaban", "take", 1),
            ("take", "take apixaban", 1),
        ]
        for ref, hyp, n in cases:
            with self.subTest(ref=ref):
                self.assertEqual(summary(score_pair(ref, hyp))["medical_errors"], n)
        for text in (
            "HR 0.82",
            "HR 95% CI",
            "HR called at 11",
            "BP stock",
            "PaO2 90",
            "SpO2 97%",
            "O2 sat in the waiting room",
        ):
            self.assertEqual(fidelity.medical_text(text, False), text)
        self.assertGreater(score_pair("BP 120/80", "BP 120/60")["word_wrong"], 0)
        self.assertEqual(score_pair("apixaban", "")["drug_dropped"], 1)

    def test_semantic_scope(self):
        for ref, hyp, status in (
            ("Any chest pain? No.", "Any chest pain? Yes.", "changed"),
            ("Any chest pain? No.", "Any chest pain? No.", "preserved"),
            ("Any chest pain? No fever.", "Any chest pain? Yes.", "abstain"),
            ("Denies cough", "No cough", "preserved"),
            ("Reports cough", "Denies cough", "changed"),
            ("Possible pneumonia", "Confirmed pneumonia", "changed"),
            ("Her mother has diabetes", "The patient has diabetes", "changed"),
            ("History of asthma", "Currently has asthma", "changed"),
            ("Left arm pain", "Right arm pain", "changed"),
            ("Start warfarin", "Stop warfarin", "changed"),
            ("Possible pneumonia", "Pneumonia", "abstain"),
            ("No fever but cough", "Fever but no cough", "abstain"),
            ("No cough", "", "abstain"),
            ("Reports cough", "Reports fever", "abstain"),
        ):
            with self.subTest(ref=ref, hyp=hyp):
                self.assertEqual(assertions.compare(ref, hyp)["status"], status)

    def test_quantities(self):
        for ref, hyp, n in (
            ("Take metformin five milligrams", "Take metformin 5 mg", 0),
            ("Take metformin 5 mg", "Take metformin 50 mg", 1),
            ("Take metformin 5 mg", "Take metformin 5 mcg", 1),
            ("Take metformin 5 mg", "Take metformin", 1),
        ):
            with self.subTest(hyp=hyp):
                self.assertEqual(
                    score_pair(ref, hyp)["medication_quantity_wrong_or_missing"], n
                )
        c = score_pair(
            "Take metformin 500 mg and lisinopril 10 mg",
            "Take lisinopril 500 mg and metformin 10 mg",
        )
        self.assertEqual(c["quantity_drug_binding_mismatch_candidates"], 2)

    def test_unverifiable_dose_is_an_abstention(self):
        for hyp in ("Metformin 50 Tablet", "Metformin", "Metformin 50 mg"):
            c = score_pair("Metformin 50 Tablet", hyp)
            self.assertEqual(c["medication_quantity_excluded_reference"], 1)
            self.assertEqual(c["medication_quantity_reference"], 0)
            self.assertEqual(c["medication_quantity_wrong_or_missing"], 0)
        c = score_pair("Take metformin 50 mg", "Metformin 50 Tablet")
        self.assertEqual(c["medication_quantity_reference"], 1)
        self.assertEqual(c["medication_quantity_unverifiable_prediction"], 1)
        self.assertEqual(c["medication_quantity_wrong_or_missing"], 0)
        from quantities import extract, score

        a = extract("Metformin 50 Tablet and take 5 mg")["facts"]
        b = extract("take 5 mg")["facts"]
        counts, _ = score(a, b)
        self.assertEqual(counts["correct"], 1)
        self.assertEqual(counts["excluded_reference"], 1)

    def test_manifest_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            refs, preds = Path(tmp) / "r", Path(tmp) / "p"
            r = {
                "id": "one",
                "dataset": "test",
                "language": "en",
                "reference": "metformin",
            }
            p = {"id": "one", "status": "empty", "prediction": ""}
            for invalid in (
                dict(r, language="de"),
                dict(r, dictated_punctuation=1),
                dict(r, branded_drug_context="true"),
            ):
                refs.write_text(json.dumps(invalid))
                preds.write_text(json.dumps(p))
                with self.assertRaises(ValueError):
                    score_manifest(refs, preds)
            refs.write_text(json.dumps(r))
            for invalid in (
                dict(p, prediction="word"),
                dict(p, status="failed"),
                dict(p, errors=["timeout"]),
            ):
                preds.write_text(json.dumps(invalid))
                with self.assertRaises(ValueError):
                    score_manifest(refs, preds)
            preds.write_text(json.dumps(p))
            output = score_manifest(refs, preds, True, True)
            self.assertEqual(output["pooled"]["medical_dropped"], 1)
            self.assertEqual(
                output["evidence_by_id"]["one"]["medical_operations"][0]["type"],
                "missing",
            )
            json.dumps(output)
            self.assertIsNone(summary(Counter())["medical_error_pct"])
