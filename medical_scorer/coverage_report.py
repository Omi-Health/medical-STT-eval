"""Show clinical counts, coverage and eligibility on a frozen ranking set."""
import argparse
import json
from pathlib import Path
import tempfile
from collections import Counter, defaultdict
import targets

import reference_board as rb


def score_coverage(board, path):
    reference = {rb.row_key(row): row for row in board["rows"]}
    successful, seen = {}, set()
    for row in rb.read_rows(path):
        key = rb.row_key(row)
        if key not in reference or key in seen:
            raise ValueError(f"duplicate or unexpected prediction {key}")
        seen.add(key)
        if row.get("status") in ("ok", "empty"):
            # The strict scorer below validates text, status and error fields.
            successful[key] = row
        elif row.get("status") not in ("failed", "error", "timeout"):
            raise ValueError(f"unknown capture status for {key}")
    annotated=defaultdict(Counter)
    for key,pred in successful.items():
        ref=reference[key]
        if ref.get("targets"):
            _,spans=targets.score(ref["reference"],pred["prediction"],ref["targets"])
            for span in spans:
                bucket=annotated[span["category"]]
                bucket["reference"]+=1
                bucket["edited"]+=int(not span["verbatim_retained"])
    by_dataset = {}
    for dataset in sorted({k[0] for k in reference}):
        refs = {k for k in reference if k[0] == dataset}
        by_dataset[dataset] = {"scored":len(refs & successful.keys()), "expected":len(refs),
                               "failed":len(refs & (seen - successful.keys())), "missing":len(refs - seen)}
    totals = {field:sum(counts[field] for counts in by_dataset.values())
              for field in ("scored", "expected", "missing", "failed")}
    result = {"board_sha256":board["board_sha256"], "profile_sha256":board["profile_sha256"],
              "coverage":totals, "coverage_by_dataset":by_dataset, "annotated_spans_by_category":dict(annotated), "rank_eligible":len(successful)==len(reference)}
    if successful:
        subset = {k:v for k,v in board.items() if k not in ("rows","board_sha256")}
        subset["rows"] = [reference[key] for key in sorted(successful)]
        subset["board_sha256"] = rb.digest(subset)
        with tempfile.TemporaryDirectory() as folder:
            predictions = Path(folder) / "scored.jsonl"
            predictions.write_text("".join(json.dumps(successful[k])+"\n" for k in sorted(successful)))
            scores = rb.evaluate(subset, predictions)
        result.update(scored_subset_sha256=subset["board_sha256"], pooled=scores["pooled"], by_dataset=scores["by_dataset"])
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("board", type=Path)
    cli.add_argument("systems", nargs="+", metavar="NAME=predictions.jsonl")
    cli.add_argument("--json", action="store_true")
    args = cli.parse_args()
    board = rb.load_board(args.board)
    results = {}
    for item in args.systems:
        name, sep, path = item.partition("=")
        if not sep or not name or name in results:
            cli.error("supply distinct NAME=predictions.jsonl arguments")
        results[name] = score_coverage(board, Path(path))
    if args.json:
        print(json.dumps(results, sort_keys=True))
        return
    print("| Rank | System | Scored/expected | Failed | Missing | WER | Named drugs wrong+dropped / ref | Added drugs | Doses missed / ref |")
    print("|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    def order(pair):
        score = pair[1].get("pooled", {}).get("word_error_pct")
        return (not pair[1]["rank_eligible"], score is None, score or 0.0, pair[0])
    for index, (name, res) in enumerate(sorted(results.items(), key=order), 1):
        s, c = res.get("pooled"), res["coverage"]
        rank = index if res["rank_eligible"] and s["word_error_pct"] is not None else "—"
        wer = f"{s['word_error_pct']:.2f}%" if s and s["word_error_pct"] is not None else "—"
        drugs = f"{s.get('drug_wrong',0)+s.get('drug_dropped',0)}/{s.get('drug_reference',0)}" if s else "—"
        added = s.get('drug_added',0) if s else "—"
        doses = f"{s.get('dose_miss',0)}/{s.get('dose_ref',0)}" if s else "—"
        print(f"| {rank} | {name} | {c['scored']}/{c['expected']} | {c.get('failed',0)} | {c.get('missing',0)} | {wer} | {drugs} | {added} | {doses} |")


if __name__ == "__main__":
    main()
