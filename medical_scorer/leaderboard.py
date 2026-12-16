"""Compare saved English transcripts locally. With no arguments, run the bundled example."""
import argparse
import hashlib
import json
from fractions import Fraction
from pathlib import Path

METRICS = (
    ("WER", "word_edits", "word_reference"),
    ("M-WER", "medical_edits", "medical_reference"),
    ("Drug errors", "drug_edits", "drug_reference"),
    ("Dose errors", "ordered_wrong_missing", "ordered_reference"),
)


def rate(row, metric):
    _, errors, total = metric
    return Fraction(row[errors], row[total]) if row[total] else None


def percent(value, digits=2):
    return f"{float(value * 100):.{digits}f}%" if value is not None else "n/a"


def markdown_table(header, rows, text_cols=1):
    def line(cells):
        return "| " + " | ".join(cells) + " |"

    rule = ["---"] * text_cols + ["---:"] * (len(header) - text_cols)
    return "\n".join(line(cells) for cells in [header, rule, *rows])


def add_metric_medals(rows, scores, start=2):
    """Decorate each error column independently. Tied rates share a place."""
    for index, column in enumerate(zip(*scores, strict=True), start=start):
        best = sorted(value for value in column if value is not None)[:3]
        for row, value in zip(rows, column, strict=True):
            if value in best:
                medal = ("🥇", "🥈", "🥉")[best.index(value)]
                row[index] = f"{medal} {row[index]}"


def leaderboard(models, coverage=False, *, medals=False):
    """Rank by the exact word error fraction. Equal rates share a rank."""
    scores = {name: [rate(r, metric) for metric in METRICS] for name, r in models.items()}
    ranked = sorted(scores, key=lambda k: (scores[k][0] is None, scores[k][0], k.casefold()))
    word_rates = [scores[k][0] for k in ranked if scores[k][0] is not None]
    precision = 3 if len(set(word_rates)) != len({percent(x) for x in word_rates}) else 2
    header = ["Rank", "Model"] + [m[0] for m in METRICS]
    if coverage:
        header.append("Returned")
    rows = []
    for name in ranked:
        primary = scores[name][0]
        rank = 1 + word_rates.index(primary) if primary is not None else "n/a"
        label = name.replace("|", "&#124;").replace("\n", " ")
        cells = [str(rank), label, percent(primary, precision)] + [percent(v) for v in scores[name][1:]]
        if coverage:
            row = models[name]
            cells.append(f"{row['returned']:,}/{row['expected']:,}")
        rows.append(cells)
    if medals:
        add_metric_medals(rows, [scores[name] for name in ranked])
    return markdown_table(header, rows, 2)


def compare(references, systems, annotations=None, show_targets=False):
    import reference_board as rb

    return compare_board(rb.prepare(references, annotations), systems, show_targets=show_targets or annotations is not None)


def compare_board(board, systems, show_targets=False):
    import reference_board as rb

    results = {}
    target_rows = []
    for name, path in systems.items():
        r = rb.evaluate(board, path)["pooled"]
        if show_targets:
            for key, count in sorted(r.items()):
                if key.startswith("source_target_") and key.endswith("_reference") and count:
                    category = key[len("source_target_"):-len("_reference")]
                    edited = r.get(f"source_target_{category}_edited", 0)
                    target_rows.append([name.replace("|", "&#124;"), category.replace("|", "&#124;"),
                                        str(count - edited), str(count)])
        results[name] = {
            "medical_edits": r["medical_errors"], "medical_reference": r.get("medical_reference", 0),
            "word_edits": r["word_errors"], "word_reference": r.get("reference_words", 0),
            "drug_edits": r["drug_errors"], "drug_reference": r.get("drug_reference", 0),
            "ordered_wrong_missing": r.get("medication_quantity_wrong_or_missing", 0),
            "ordered_reference": r.get("medication_quantity_reference", 0),
        }
    table = leaderboard(results)
    if target_rows:
        table += "\n\nVerbatim retention of annotated terms (including source labels)\n\n"
        table += markdown_table(["Model", "Category", "Kept", "Total"], target_rows, 2)
    elif show_targets:
        table += "\n\nNo annotated terms matched. Check the reference phrases and review queue."
    return table


def audio_manifest(path):
    """Build input for benchmark_adapters without putting answer text in the manifest."""
    import reference_board as rb

    rows = []
    seen = set()
    for row in rb.read_rows(path):
        key = rb.row_key(row)
        if row.get("language") != "en" or not isinstance(row.get("reference"), str):
            raise ValueError(f"Expected an English reference for {key}")
        if key in seen or not isinstance(row.get("audio"), str) or not row["audio"].strip():
            raise ValueError(f"Duplicate ID or missing audio path for {key}")
        seen.add(key)
        audio = (path.parent / row["audio"]).resolve()
        with audio.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        item = {"dataset": key[0], "id": key[1], "audio": str(audio), "wire_sha256": digest}
        for field in ("scenario", "reference_form"):
            if field in row:
                item[field] = row[field]
        rows.append(json.dumps(item))
    if not rows:
        raise ValueError("Empty manifest")
    return "\n".join(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", nargs="?", type=Path,
                        help="Reference JSONL, or a prepared board.json when using --board")
    parser.add_argument("--board", action="store_true",
                        help="Use the saved reference and clinical terms without extracting them again")
    parser.add_argument("systems", nargs="*", metavar="NAME=predictions.jsonl")
    parser.add_argument("--audio-manifest", action="store_true", help="Print local WAV paths and checksums")
    parser.add_argument("--terms", action="store_true", help="Include retention of your reference terms")
    parser.add_argument("--annotations", type=Path, help="Approved extra reference terms to score separately")
    args = parser.parse_args(argv)
    if args.board and (not args.references or args.audio_manifest or args.annotations):
        parser.error("Use --board with a prepared board and predictions. Include annotations during preparation.")
    if (args.annotations or args.terms) and (args.audio_manifest or not args.references):
        parser.error("Use --terms or --annotations with a reference file and predictions")
    try:
        if args.audio_manifest:
            if not args.references or args.systems:
                parser.error("Supply only a reference JSONL file with --audio-manifest")
            print(audio_manifest(args.references))
        elif not args.references:
            ex = Path(__file__).parent / "examples"
            print(compare([ex / "references.jsonl", ex / "my-references.jsonl"], {
                "Drug substitution": ex / "drug-substitution.jsonl",
                "Dose changes": ex / "combined-predictions.jsonl",
            }))
        else:
            systems = {}
            for arg in args.systems:
                name, _, filename = arg.partition("=")
                if not name.strip() or not filename or name in systems:
                    parser.error("Use a unique NAME=predictions.jsonl for each model")
                systems[name] = Path(filename)
            if not systems:
                parser.error("Add one or more NAME=predictions.jsonl arguments")
            if args.board:
                import reference_board as rb

                board = rb.load_board(args.references)
                show_targets = args.terms or any(row.get("targets") for row in board["rows"])
                print(compare_board(board, systems, show_targets=show_targets))
            else:
                print(compare([args.references], systems, args.annotations, args.terms))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
