"""Compare original and listening-reviewed clinical mentions on a frozen English board."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import jiwer

import clinical_scorer
import fidelity
import medication_facts
import reference_board
import score
import targets

KINDS = {"medical": "medical", "drug": "reviewed_drug"}


def freeze_row(row, edits):
    """Apply original character offsets first and resolve masks before seeing predictions."""
    source = row["reference"]
    pieces = []
    masks = []
    end = length = 0
    for edit in sorted(edits, key=lambda e: e["start"]):
        a, b = edit["start"], edit["end"]
        if (
            not (type(a) is int and type(b) is int and end <= a < b <= len(source))
            or source[a:b] != edit["quote"]
        ):
            raise ValueError("stale, overlapping, or invalid listening span")
        action = edit["action"]
        if action not in {"keep", "replace", "exclude"}:
            raise ValueError("unknown listening action")
        gap = source[end:a]
        new = edit["replacement"] if action == "replace" else source[a:b]
        if not isinstance(new, str) or not edit.get("basis"):
            raise ValueError("invalid replacement or missing decision provenance")
        length += len(gap)
        if action == "exclude":
            masks.append((length, length + len(new)))
        pieces.extend((gap, new))
        length += len(new)
        end = b
    text = "".join(pieces) + source[end:]
    slots = {}
    for lane in KINDS:
        transform = (
            (lambda t: fidelity.medical_text(t, row["dictated_punctuation"]))
            if lane == "medical"
            else (lambda t: t)
        )
        words = clinical_scorer.tokens(transform(text))
        held = set()
        for a, b in masks:
            start = clinical_scorer.tokens(transform(text[:a]))
            stop = clinical_scorer.tokens(transform(text[:b]))
            if (
                start != words[: len(start)]
                or stop != words[: len(stop)]
                or len(start) == len(stop)
            ):
                raise ValueError("mask crosses a normalized token boundary")
            held.update(range(len(start), len(stop)))
        slots[lane] = held
    return text, slots


def load_reviews(board, paths):
    rows = {reference_board.row_key(row): row for row in board["rows"]}
    selected = {}
    for path in paths:
        artifact = json.loads(path.read_bytes())
        if artifact["schema"] != "medical-listening/1" or not artifact["version"]:
            raise ValueError("unknown listening schema/version")
        if artifact.get("board_sha256", board["board_sha256"]) != board["board_sha256"]:
            raise ValueError("listening edition was frozen for another board")
        for item in artifact["records"]:
            key = reference_board.row_key(item)
            if key in selected or key not in rows:
                raise ValueError(f"duplicate or missing review record {key}")
            row = rows[key]
            if item["reference_sha256"] != row["reference_sha256"]:
                raise ValueError(f"reference hash mismatch for {key}")
            if item.get("source_revision") and item["source_revision"] != row.get(
                "source_revision"
            ):
                raise ValueError(f"source revision mismatch for {key}")
            selected[key] = freeze_row(row, item["edits"])
    return selected


def operation_counts(text, pred, row, masks):
    counts = Counter()
    for lane, kind in KINDS.items():

        def render(value):
            return (
                fidelity.medical_text(value, row["dictated_punctuation"])
                if lane == "medical"
                else value
            )

        ref_text, hyp_text = render(text), render(pred)
        ops = clinical_scorer.score(ref_text, hyp_text, kind)["operations"]
        held = masks.get(lane, set())
        held_hyp = set()
        if held:
            ref_words = clinical_scorer.tokens(ref_text)
            hyp_words = clinical_scorer.tokens(hyp_text)
            chunks = jiwer.process_words(
                " ".join(ref_words), " ".join(hyp_words)
            ).alignments[0]
            for chunk in chunks:
                if (
                    chunk.ref_end_idx - chunk.ref_start_idx
                    == chunk.hyp_end_idx - chunk.hyp_start_idx
                ):
                    held_hyp.update(
                        chunk.hyp_start_idx + pos - chunk.ref_start_idx
                        for pos in held
                        if chunk.ref_start_idx <= pos < chunk.ref_end_idx
                    )
        for op in ops:
            ref = op["reference"]
            if ref is None and op["hypothesis"]["position"] in held_hyp:
                continue
            if ref and ref["position"] in held:
                counts[lane + "_excluded"] += 1
                continue
            counts[lane + "_" + op["type"]] += 1
    return counts


def metrics(counts):
    result = {}
    for lane in KINDS:
        c = {
            op: counts[lane + "_" + op]
            for op in ("correct", "wrong", "missing", "extra", "excluded")
        }
        c["wrong_or_missing"] = c["wrong"] + c["missing"]
        c["reference"] = c["correct"] + c["wrong_or_missing"]
        result[lane] = c
    return result


def predictions(board, path):
    data = {}
    for p in reference_board.read_rows(path):
        key = reference_board.row_key(p)
        value = p.get("prediction")
        if (
            key in data
            or p.get("status") not in ("ok", "empty")
            or not isinstance(value, str)
            or (p["status"] == "empty" and value.strip())
            or p.get("error")
            or p.get("errors")
        ):
            raise ValueError(f"duplicate, failed, or malformed prediction {key}")
        data[key] = value
    if data.keys() != {reference_board.row_key(r) for r in board["rows"]}:
        raise ValueError("predictions do not cover the exact board")
    return data


def compare(board, reviews, data):
    before, after = Counter(), Counter()
    for row in board["rows"]:
        key = reference_board.row_key(row)
        base = operation_counts(row["reference"], data[key], row, {})
        before.update(base)
        if key in reviews:
            text, masks = reviews[key]
            after.update(operation_counts(text, data[key], row, masks))
        else:
            after.update(base)
    return {"original": metrics(before), "reviewed": metrics(after)}


def flags(row, prediction):
    evidence = {}
    score.score_pair(
        row["reference"],
        prediction,
        row["branded_drug_context"],
        row["dictated_punctuation"],
        evidence=evidence,
        prepared=row["facts"],
    )
    disputes = set()
    for op in evidence["named_drug_operations"]:
        if op["type"] != "correct":
            ref = op["reference"]
            disputes.add(
                ("drug", "normalized_token", ref["position"])
                if ref
                else ("drug", "whole_record", -1)
            )
    for op in evidence["quantity_operations"]:
        ref, hyp = op["reference"], op["hypothesis"]
        if not op["correct"] and any(
            x and x["category"] == "medication_quantity" for x in (ref, hyp)
        ):
            disputes.add(
                ("dose", "character", ref["start"])
                if ref
                else ("dose", "whole_record", -1)
            )
    for lane in ("dose", "drug_bound_dose"):
        if evidence[lane]["missing"] or evidence[lane]["extra_candidates"]:
            disputes.add((lane, "whole_record", -1))
    ref_candidates = set(row["facts"]["medication"]["possible_drugs"])
    hyp_candidates = set(
        medication_facts.reference_facts(prediction, row["branded_drug_context"])[
            "possible_drugs"
        ]
    )
    if ref_candidates != hyp_candidates:
        disputes.add(("possible_drug", "whole_record", -1))
    drug_targets = [
        t
        for t in row.get("targets", [])
        if t["category"]
        in {"drugs", "drug", "medication", "dose", "dosage", "medical_term"}
    ]
    if drug_targets:
        for t in targets.score(row["reference"], prediction, drug_targets)[1]:
            if not t["verbatim_retained"]:
                disputes.add((t["category"], "character", t["start"]))
    return disputes


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("compare", "queue"))
    cli.add_argument("board", type=Path)
    cli.add_argument("systems", nargs="+", metavar="NAME=predictions.jsonl")
    cli.add_argument("--reviews", type=Path, nargs="+")
    args = cli.parse_args()
    board = reference_board.load_board(args.board)
    if args.action == "compare" and not args.reviews:
        cli.error("compare requires a versioned --reviews file")
    if args.action == "queue" and args.reviews:
        cli.error("queue uses the original board")
    reviews = load_reviews(board, args.reviews or [])
    models, queue = {}, {}
    for spec in args.systems:
        name, sep, path = spec.partition("=")
        if not name or not sep or not path or name in models:
            cli.error("expected a unique NAME=predictions.jsonl")
        data = predictions(board, Path(path))
        if args.action == "compare":
            models[name] = compare(board, reviews, data)
        else:
            models[name] = None
            for row in board["rows"]:
                key = reference_board.row_key(row)
                disputed = flags(row, data[key])
                if disputed:
                    queue.setdefault(key, set()).update(disputed)
    if args.action == "queue":
        for (dataset, item), found in sorted(queue.items()):
            print(
                json.dumps(
                    {
                        "dataset": dataset,
                        "id": item,
                        "board_sha256": board["board_sha256"],
                        "disputed_reference_locations": sorted(found),
                    },
                    sort_keys=True,
                )
            )
    else:
        print(
            json.dumps(
                {
                    "headline": "original_reference",
                    "board_sha256": board["board_sha256"],
                    "profile_sha256": board["profile_sha256"],
                    "review_code_sha256": hashlib.sha256(
                        Path(__file__).read_bytes()
                    ).hexdigest(),
                    "review_files_sha256": sorted(
                        hashlib.sha256(p.read_bytes()).hexdigest() for p in args.reviews
                    ),
                    "systems": models,
                },
                indent=2,
                sort_keys=True,
            )
        )


if __name__ == "__main__":
    main()
