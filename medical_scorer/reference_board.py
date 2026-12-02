"""Prepare reviewable English reference facts, then score complete batch predictions offline."""
import argparse
from collections import Counter, defaultdict
import hashlib
import importlib.metadata
import json
from pathlib import Path

import clinical_scorer
import fidelity
import medication_facts
import quantities
import score
import source_labels
import targets

SCHEMA = "medical-reference-board/1"


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def read_rows(path):
    with path.open(encoding="utf-8") as file:
        for idx, line in enumerate(file, 1):
            try:
                item = json.loads(line)
                if not isinstance(item, dict):
                    raise ValueError("object required")
            except ValueError as error:
                raise ValueError(f"{path}:{idx}: {error}") from error
            yield item


def row_key(row):
    key = row.get("dataset"), row.get("id")
    if not all(isinstance(x, str) and x.strip() for x in key):
        raise ValueError("each row requires nonempty dataset and id strings")
    return key


def annotate(row):
    row_key(row)
    ref = row.get("reference")
    if row.get("language") != "en" or not isinstance(ref, str):
        raise ValueError("expected an English reference string (empty is permitted)")
    rh = hashlib.sha256(ref.encode()).hexdigest()
    if "reference_sha256" in row and rh != row["reference_sha256"]:
        raise ValueError(f"reference text hash mismatch for {row_key(row)}")
    options = {}
    for field in ("branded_drug_context", "dictated_punctuation"):
        options[field] = row.get(field, False)
        if type(options[field]) is not bool:
            raise ValueError(f"{field} must be boolean")
    # Whitelist input fields so audio locations, local paths and credentials cannot enter the board.
    result = {k: row[k] for k in ("dataset", "id", "language", "reference", "source_revision", "targets") if k in row}
    if any(k in row for k in ("target_terms", "formatting_terms", "source_entities")):
        if "targets" in row:
            raise ValueError("supply either approved verbatim targets or source labels")
        result["targets"], result["source_exclusions"] = source_labels.project(row)
    if "targets" in result:
        targets.score(ref, ref, result["targets"])
    med_text = fidelity.medical_text(ref, options["dictated_punctuation"])
    result.update(options, reference_sha256=rh, facts={
        "medical": clinical_scorer.mentions(med_text, "medical", True),
        "drugs": clinical_scorer.mentions(ref, "reviewed_drug", True),
        "quantities": quantities.extract(ref),
        "medication": medication_facts.reference_facts(ref, options["branded_drug_context"]),
    })
    return result


def check_dependencies():
    for pin in Path(__file__).with_name("requirements.txt").read_text().splitlines():
        name, expected = pin.split("==")
        if importlib.metadata.version(name) != expected:
            raise ValueError(f"install the pinned requirement {pin} before preparing or scoring")


def apply_reviews(rows, path):
    seen = set()
    for item in read_rows(path):
        key = row_key(item)
        if key not in rows or key in seen:
            raise ValueError(f"unknown or duplicate review row {key}")
        seen.add(key)
        row = rows[key]
        if item.get("reference_sha256") != row["reference_sha256"]:
            raise ValueError(f"review belongs to a different reference for {key}")
        reviewed = item.get("targets")
        if not isinstance(reviewed, list) or not reviewed:
            raise ValueError(f"review row {key} needs at least one approved target")
        for target in reviewed:
            if not isinstance(target, dict) or not isinstance(target.get("origin"), str) or not target["origin"].strip():
                raise ValueError(f"reviewed target for {key} requires an origin")
        combined = sorted(row.get("targets", []) + reviewed,
                          key=lambda t: (t["start"], t["end"], t["category"]))
        targets.score(row["reference"], row["reference"], combined)
        row["targets"] = combined


def review_queue(board):
    for row in board["rows"]:
        flags = list(row.get("source_exclusions", []))
        for span in row.get("targets", []):
            if span["category"] in {"drugs", "drug", "medication"}:
                _, names = clinical_scorer.mentions(span["text"], "reviewed_drug", True)
                if not names:
                    flags.append(dict(span, reason="no_dictionary_drug_in_source_phrase"))
        for issue in row["facts"]["quantities"]["issues"]:
            flags.append(dict(issue, reason="quantity_extraction_issue"))
        for fact in row["facts"]["quantities"]["facts"]:
            if quantities.signature(fact) is None:
                flags.append(dict(fact, reason="uncertain_quantity"))
        if flags:
            yield {"dataset": row["dataset"], "id": row["id"], "reference_sha256": row["reference_sha256"],
                   "reference": row["reference"], "review_candidates": flags}


def prepare(paths, reviews=None):
    check_dependencies()
    rows = {}
    for path in paths:
        for row in read_rows(path):
            key = row_key(row)
            if key in rows:
                raise ValueError(f"duplicate dataset/id {key}")
            rows[key] = annotate(row)
    if not rows:
        raise ValueError("empty reference board")
    if reviews is not None:
        apply_reviews(rows, reviews)
    content = {"schema": SCHEMA, "profile_sha256": score.profile_digest(),
               "rows": [rows[k] for k in sorted(rows)]}
    return {"board_sha256": digest(content), **content}


def load_board(path):
    check_dependencies()
    board = json.loads(path.read_bytes())
    signature = board.pop("board_sha256")
    if board.get("schema") != SCHEMA or board.get("profile_sha256") != score.profile_digest():
        raise ValueError("different scorer version; rebuild the board and rescore all systems")
    if signature != digest(board):
        raise ValueError("board checksum mismatch; re-prepare from the reviewed references")
    board["board_sha256"] = signature
    return board


def evaluate(board, predictions, explain=False):
    reference = {row_key(row): row for row in board["rows"]}
    totals = defaultdict(Counter)
    seen = set()
    details = []
    for pred in read_rows(predictions):
        key = row_key(pred)
        if key not in reference or key in seen:
            raise ValueError(f"unexpected or duplicate prediction {key}")
        seen.add(key)
        text = pred.get("prediction")
        if (not isinstance(text, str) or pred.get("status") not in ("ok", "empty")
                or (pred.get("status") == "empty" and text.strip()) or pred.get("error") or pred.get("errors")):
            raise ValueError(f"failed or invalid prediction {key}; incomplete model is unranked")
        row = reference[key]
        evidence = {} if explain else None
        counts = score.score_pair(row["reference"], text, row["branded_drug_context"],
                                  row["dictated_punctuation"], evidence=evidence, prepared=row["facts"])
        counts["empty_predictions"] = int(not text.strip())
        if "targets" in row:
            extra, decisions = targets.score(row["reference"], text, row["targets"])
            counts.update(extra)
            counts["rows_with_target_annotations"] = 1
            for decision in decisions:
                metric = "source_target_" + decision["category"]
                counts[metric + "_reference"] += 1
                counts[metric + "_edited"] += int(not decision["verbatim_retained"])
            if explain:
                evidence["targets"] = decisions
        if explain:
            details.append({"dataset": key[0], "id": key[1], "counts": dict(counts), "evidence": evidence})
        totals[key[0]].update(counts)
    if seen != reference.keys():
        raise ValueError(f"{len(reference) - len(seen)} missing predictions; incomplete model is unranked")
    all_counts = Counter()
    for counts in totals.values():
        all_counts.update(counts)
    result = {"profile": fidelity.PROFILE, "profile_sha256": board["profile_sha256"],
              "board_sha256": board["board_sha256"],
              "predictions_sha256": hashlib.sha256(predictions.read_bytes()).hexdigest(),
              "by_dataset": {name: score.summary(totals[name]) for name in sorted(totals)},
              "pooled": score.summary(all_counts)}
    if explain:
        result["decisions"] = sorted(details, key=row_key)
    return result


def audit(board):
    by_dataset = defaultdict(Counter)
    for row in board["rows"]:
        counts = by_dataset[row["dataset"]]
        facts = row["facts"]
        counts.update(rows=1, clinical_mentions=len(facts["medical"][1]), named_drugs=len(facts["drugs"][1]),
                      dose_mentions=len(facts["medication"]["doses"]),
                      bound_doses=len(facts["medication"]["drug_bound_doses"]),
                      quantity_extraction_issues=len(facts["quantities"]["issues"]),
                      uncertain_quantities=sum(quantities.signature(f) is None for f in facts["quantities"]["facts"]))
        for t in row.get("targets", []):
            counts["source_target:" + t["category"]] += 1
        for item in row.get("source_exclusions", []):
            counts["source_excluded:" + item["reason"]] += 1
    return {"board_sha256": board["board_sha256"], "profile_sha256": board["profile_sha256"],
            "by_dataset": {k: dict(v) for k, v in sorted(by_dataset.items())}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    prep = commands.add_parser("prepare", help="freeze one or more labelled JSONL reference datasets")
    prep.add_argument("references", type=Path, nargs="+")
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--annotations", type=Path, help="reviewed additional exact spans, keyed by reference digest")
    queue = commands.add_parser("review-queue", help="emit JSONL reference-only candidates for manual inspection")
    queue.add_argument("board", type=Path)
    review = commands.add_parser("audit", help="inventory reference facts and source-label exclusions before inference")
    review.add_argument("board", type=Path)
    inspect = commands.add_parser("inspect", help="show one original reference, its frozen facts, spans and exclusions")
    inspect.add_argument("board", type=Path)
    inspect.add_argument("dataset")
    inspect.add_argument("id")
    evaluation = commands.add_parser("score")
    evaluation.add_argument("board", type=Path)
    evaluation.add_argument("predictions", type=Path)
    evaluation.add_argument("--explain", action="store_true")
    leaders = commands.add_parser("leaderboard", help="compare complete systems on exactly the same board")
    leaders.add_argument("board", type=Path)
    leaders.add_argument("systems", nargs="+", metavar="NAME=predictions.jsonl")
    args = parser.parse_args()
    if args.action == "prepare":
        board = prepare(args.references, args.annotations)
        args.out.write_bytes(canonical(board) + b"\n")
        print(json.dumps({"board_sha256": board["board_sha256"], "rows": len(board["rows"])}))
        return
    board = load_board(args.board)
    if args.action == "review-queue":
        for item in review_queue(board):
            print(json.dumps(item, ensure_ascii=False, sort_keys=True))
        return
    if args.action == "inspect":
        result = next((r for r in board["rows"] if row_key(r) == (args.dataset, args.id)), None)
        if result is None:
            parser.error("unknown dataset/id")
    elif args.action == "audit":
        result = audit(board)
    elif args.action == "score":
        result = evaluate(board, args.predictions, args.explain)
    else:
        result = {}
        for system in args.systems:
            name, separator, file = system.partition("=")
            if not separator or not name or name in result or not file:
                parser.error("systems must be distinct NAME=FILE arguments")
            result[name] = evaluate(board, Path(file))
        result = {"board_sha256": board["board_sha256"], "models": result,
                  "by_pooled_wer": sorted(result, key=lambda n: (result[n]["pooled"]["word_error_pct"] is None,
                                                                 result[n]["pooled"]["word_error_pct"] or 0, n))}
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
