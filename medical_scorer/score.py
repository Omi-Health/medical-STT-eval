"""Score an English reference manifest against exactly one completed prediction per ID."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import assertions
import fidelity
import jiwer

import clinical_scorer
import medication_facts
import negation
import quantities
import targets


def records(path, field):
    rows = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            row = json.loads(line)
            key = row.get("id")
            if not isinstance(key, str) or not key.strip() or key in rows:
                raise ValueError(f"{path}:{line_number}: missing or duplicate id")
            if not isinstance(row.get(field), str):
                raise ValueError(f"{path}:{line_number}: {field} must be a string")
            status = row.get("status", "ok")
            if field == "prediction" and (
                (status != "ok" and not (status == "empty" and not row[field].strip()))
                or row.get("errors")
                or row.get("error")
            ):
                raise ValueError(f"{path}:{line_number}: prediction did not complete")
            if field == "reference":
                if not isinstance(row.get("dictated_punctuation", False), bool):
                    raise ValueError(
                        f"{path}:{line_number}: dictated_punctuation must be boolean"
                    )
                if not isinstance(row.get("branded_drug_context", False), bool):
                    raise ValueError(
                        f"{path}:{line_number}: branded_drug_context must be boolean"
                    )
                if row.get("language") != "en":
                    raise ValueError(
                        f"{path}:{line_number}: this profile requires language=en"
                    )
                if (
                    not isinstance(row.get("dataset"), str)
                    or not row["dataset"].strip()
                ):
                    raise ValueError(f"{path}:{line_number}: dataset name required")
            rows[key] = row
    if not rows:
        raise ValueError(f"{path}: empty manifest")
    return rows


def score_pair(
    reference,
    prediction,
    branded_drug_context=False,
    dictated_punctuation=False,
    evidence=None,
    prepared=None,
):
    normalize = clinical_scorer.previous.NORMALIZER
    lexical = (
        (fidelity.spoken(reference), fidelity.spoken(prediction))
        if dictated_punctuation
        else (reference, prediction)
    )
    ref, hyp = (normalize(text) for text in lexical)
    counts = Counter(reference_words=len(ref.split()), recordings=1)
    if ref:
        aligned = jiwer.process_words(ref, hyp)
        counts.update(
            word_wrong=aligned.substitutions,
            word_dropped=aligned.deletions,
            word_added=aligned.insertions,
        )
    else:
        counts.update(
            word_added=len(hyp.split()),
            empty_references=1,
            nonempty_on_empty=int(bool(hyp)),
        )
    med_ref, med_hyp = (
        fidelity.medical_text(text, dictated_punctuation)
        for text in (reference, prediction)
    )
    if dictated_punctuation:
        for side, original in (("reference", reference), ("prediction", prediction)):
            for kind, n in fidelity.dictation_anatomy(original)[1].items():
                counts[f"dictation_colon_{side}_{kind}"] = n
    medical = clinical_scorer.score(med_ref, med_hyp, reference_mentions=prepared["medical"] if prepared is not None else None)
    drug_result = clinical_scorer.score(reference, prediction, "reviewed_drug", prepared["drugs"] if prepared is not None else None)
    drugs = drug_result["sequence"]
    for prefix, result in (("medical", medical), ("drug", drugs)):
        for name, source in (
            ("reference", "reference"),
            ("correct", "correct"),
            ("wrong", "wrong"),
            ("dropped", "missing"),
            ("added", "extra"),
        ):
            counts[f"{prefix}_{name}"] = result[source]
    # A reviewer can inspect dictation bias without discarding genuine anatomical uses.
    for op in medical["operations"]:
        if op["type"] != "correct" and any(
            mention and mention["key"] == "colon"
            for mention in (op["reference"], op["hypothesis"])
        ):
            counts["colon_error_candidates"] += 1
    counts["unscored_extra_candidates"] = medical["unscored_extra_candidates"]
    panel = assertions.compare(reference, prediction)
    counts["assertion_" + panel["status"]] = 1
    cues, cue_evidence = negation.negation(med_ref, med_hyp, medical)
    for name in ("neg_ref", "neg_kept", "neg_dropped", "neg_added"):
        counts[name] = cues[name]
    quant, ops = quantities.score(
        prepared["quantities"]["facts"] if prepared is not None else quantities.extract(reference)["facts"], quantities.extract(prediction)["facts"]
    )
    for name in (
        "reference",
        "missing",
        "changed_or_unverifiable",
        "changed",
        "unverifiable_prediction",
        "extra_candidates",
        "excluded_reference",
        "drug_binding_mismatch_candidates",
    ):
        counts["quantity_" + name] = quant.get(name, 0)
    for op in ops:
        item = op["reference"]
        if not item or item["category"] != "medication_quantity":
            continue
        if item.get("excluded"):
            counts["medication_quantity_excluded_reference"] += 1
            continue
        counts["medication_quantity_reference"] += 1
        hyp_item = op["hypothesis"]
        if hyp_item and quantities.signature(hyp_item) is None:
            counts["medication_quantity_unverifiable_prediction"] += 1
        else:
            counts["medication_quantity_wrong_or_missing"] += int(not op["correct"])
    rx = prepared["medication"] if prepared is not None else None
    counts.update(medication_facts.extras(reference, prediction, branded_drug_context, rx, evidence))
    counts.update(medication_facts.frequency(reference, prediction, rx["frequency"] if rx is not None else None))
    if evidence is not None:
        evidence.update(
            medical_operations=medical["operations"],
            named_drug_operations=drug_result["operations"],
            medical_alignment=medical["alignment_path"],
            assertion=panel,
            negation=cue_evidence,
            quantity_operations=ops,
        )
    return counts


def summary(counts):
    result = dict(counts)
    for prefix, denominator in (
        ("word", "reference_words"),
        ("medical", "medical_reference"),
        ("drug", "drug_reference"),
    ):
        errors = sum(
            counts[f"{prefix}_{kind}"] for kind in ("wrong", "dropped", "added")
        )
        result[prefix + "_errors"] = errors
        result[prefix + "_error_pct"] = (
            100 * errors / counts[denominator] if counts[denominator] else None
        )
    if counts["rows_with_target_annotations"]:
        result["target_edit_pct"] = (
            100 * counts["target_edited"] / counts["target_reference"]
            if counts["target_reference"]
            else None
        )
    return result


def profile_digest():
    directory = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    modules = (
        "alignment.py",
        "reference_board.py",
        "source_labels.py",
        "assertions.py",
        "clinical_canonicalizer.py",
        "clinical_core.py",
        "clinical_scorer.py",
        "clinical_vocabulary.json",
        "english.json",
        "fact_normalizer/__init__.py",
        "fact_normalizer/english_abbreviations.py",
        "fact_normalizer/normalizer.py",
        "fidelity.py",
        "medical_terms_list.py",
        "medication_facts.py",
        "negation.py",
        "numbers_en.py",
        "quantities.py",
        "requirements.txt",
        "reviewed_drugs.json",
        "score.py",
        "targets.py",
        "text_normalizer.py",
        "units.json",
        "vocabulary_sources.json",
    )
    for name in sorted(modules):
        path = directory / name
        digest.update(path.relative_to(directory).as_posix().encode() + b"\x00")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def score_manifest(ref_path, pred_path, per_record=False, explain=False):
    refs = records(ref_path, "reference")
    preds = records(pred_path, "prediction")
    if refs.keys() != preds.keys():
        raise ValueError(
            f"ID mismatch: {len(refs.keys()-preds.keys())} missing, {len(preds.keys()-refs.keys())} extra"
        )
    by_dataset = defaultdict(Counter)
    details = {}
    explanations = {}
    for key, row in refs.items():
        evidence = {} if explain else None
        counts = score_pair(
            row["reference"],
            preds[key]["prediction"],
            row.get("branded_drug_context", False),
            row.get("dictated_punctuation", False),
            evidence=evidence,
        )
        if "targets" in row:
            extra, spans = targets.score(
                row["reference"], preds[key]["prediction"], row["targets"]
            )
            counts.update(extra)
            counts["rows_with_target_annotations"] = 1
            if explain:
                evidence["targets"] = spans
        if explain:
            explanations[key] = evidence
        by_dataset[row["dataset"]].update(counts)
        if per_record:
            details[key] = dict(counts)
    total = Counter()
    for counts in by_dataset.values():
        total.update(counts)
    result = {
        "profile": fidelity.PROFILE,
        "profile_sha256": profile_digest(),
        "reference_sha256": hashlib.sha256(ref_path.read_bytes()).hexdigest(),
        "predictions_sha256": hashlib.sha256(pred_path.read_bytes()).hexdigest(),
        "by_dataset": {
            key: summary(counts) for key, counts in sorted(by_dataset.items())
        },
        "pooled": summary(total),
    }
    if per_record:
        result["by_id"] = details
    if explain:
        result["evidence_by_id"] = explanations
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--per-record", action="store_true")
    parser.add_argument(
        "--explain",
        action="store_true",
        help="include source-text excerpts and operations per ID",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            score_manifest(
                args.references, args.predictions, args.per_record, args.explain
            ),
            indent=2,
            sort_keys=True,
        )
    )
