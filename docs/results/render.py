"""Rebuild public Markdown tables from aggregate counts. No network access."""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "medical_scorer"))
from leaderboard import METRICS, add_metric_medals, leaderboard, markdown_table, percent, rate

FULL = {"PriMock57": 57, "Fareez OSCE": 272, "Eka": 3619, "MultiMed": 4751}
DICTATION = {"MED-Term": 200, "Med-Dictate": 24}
RT_OMI = ("Omi Medical 2", "Closing transcript")
RT_DICTATION = {"Omi Medical 2": "Formatted", "Deepgram Nova-3 Medical": "Dictation"}
FORMATS = {"Omi Medical 2": "Formatted", "Deepgram Nova-3 Medical": "Dictation",
           "ElevenLabs Scribe v3": "Transcript edit", "OpenAI GPT Transcribe": "Formatting prompt"}
COUNTS = [key for _, num, den in METRICS for key in (num, den)] + [
    "amount_missing", "amount_reference", "ordered_unverifiable"]
COVERAGE = ["expected", "returned", "review_flagged", "missing"]
START = "<!-- results -->"
END = "<!-- /results -->"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def load(path=HERE / "scores.csv"):
    groups = defaultdict(dict)
    denominators = {}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = ["dataset", "mode", "model", "setting", "status", *COVERAGE, *COUNTS]
        require(sorted(reader.fieldnames or []) == sorted(fields), "Unexpected public score columns")
        for r in reader:
            ds, mode, model, setting = [r[k] for k in ("dataset", "mode", "model", "setting")]
            context = (ds, mode, model, setting)
            require(None not in r and ds in FULL | DICTATION, context)
            group = groups[mode, ds]
            require((model, setting) not in group, f"Duplicate {context}")
            group[model, setting] = r
            for field in COVERAGE:
                r[field] = int(r[field])
            n, got, flagged = r["expected"], r["returned"], r["review_flagged"]
            expected = (FULL | DICTATION)[ds]
            require(0 <= flagged <= got <= n == expected and n - got == r["missing"], context)
            if r["status"] == "paused":
                require(got < n and all(r[k] == "" for k in COUNTS), context)
                continue
            require(r["status"] == ("gaps" if got < n else "flagged" if flagged else "complete"), context)
            for k in COUNTS:
                r[k] = int(r[k])
                require(r[k] >= 0, context)
                if k.endswith("_reference"):
                    value = denominators.setdefault((ds, k), r[k])
                    require(r[k] == value, f"Unmatched denominator {context}, {k}")
    require(len(groups) == 2 * (len(FULL) + len(DICTATION)), "Unexpected dataset or mode")
    for mode, count in [("Batch", 11), ("Realtime", 11)]:
        models = set(groups[mode, "PriMock57"])
        require(len({k[0] for k in models}) == count == len(models), mode)
        for ds in FULL:
            require(set(groups[mode, ds]) == models, (mode, ds))
        if mode == "Realtime":
            require(RT_OMI in models, "Use standard Omi closing transcripts on the four main sets")
            expected = {(name, RT_DICTATION.get(name, setting)) for name, setting in models}
            for ds in DICTATION:
                require(set(groups[mode, ds]) == expected, (mode, ds))
    for ds in DICTATION:
        expected = set(FORMATS.items()) | {(m, "Standard") for m in FORMATS}
        require(set(groups["Dictation", ds]) == expected, ds)
    return groups


def pool(groups, mode):
    """Take each model once per dataset. A stopped run cannot earn a pooled score."""
    datasets = DICTATION if mode == "Dictation" else FULL
    systems = defaultdict(list)
    for ds in datasets:
        for (name, setting), row in groups[mode, ds].items():
            if mode == "Dictation" and setting == "Standard":
                continue
            systems[name].append(row)
    totals = {}
    for name, rows in systems.items():
        require(len(rows) == len(datasets) and {r["dataset"] for r in rows} == set(datasets), name)
        if any(r["status"] == "paused" for r in rows):
            continue
        totals[name] = {k: sum(r[k] for r in rows) for k in COUNTS + COVERAGE}
    return totals


def details(group):
    def order(r):
        wer = None if r["status"] == "paused" else rate(r, METRICS[0])
        return (wer is None, wer, r["model"].casefold(), r["setting"])

    rows = []
    scores = []
    metrics = [*METRICS[:3], ("Amount misses", "amount_missing", "amount_reference"), METRICS[3]]
    for r in sorted(group.values(), key=order):
        label = r["model"]
        scores.append([rate(r, m) if r["status"] != "paused" else None for m in metrics])
        if r["mode"] == "Dictation" or (r["dataset"] in DICTATION and r["setting"] in RT_DICTATION.values()):
            label += " · " + r["setting"].lower()
        coverage = f"{r['returned']:,}/{r['expected']:,}"
        if r["status"] == "paused":
            values = ["Paused"] + ["n/a"] * 4
        else:
            values = [percent(rate(r, m)) for m in METRICS[:2]]
            values.extend(f"{r[a]:,}/{r[b]:,}" for _, a, b in metrics[2:])
        rows.append([label, coverage, *values])
    add_metric_medals(rows, scores)
    return markdown_table(["Model", "Returned", "WER", "M-WER", "Drug edits", "Amount misses", "Dose errors"], rows)


def panels(groups):
    sections = []
    for ds in FULL | DICTATION:
        for mode in (("Dictation", "Realtime") if ds in DICTATION else ("Batch", "Realtime")):
            group = groups[mode, ds]
            title = "formatted dictation" if mode == "Dictation" else mode.lower()
            sections.extend([f"### {ds} {title}", details(group)])
    return "\n\n".join(sections)


def render(path, blocks, check):
    original = path.read_text(encoding="utf-8")
    parts = original.split(START)
    require(len(parts) == len(blocks) + 1 and original.count(END) == len(blocks), path)
    updated = parts[0]
    for part, block in zip(parts[1:], blocks):
        _, suffix = part.split(END)
        updated += f"{START}\n\n{block}\n\n{END}{suffix}"
    if check:
        require(original == updated, f"Stale tables in {path}")
    elif original != updated:
        path.write_text(updated, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Report stale tables without changing them")
    args = parser.parse_args()
    groups = load()
    full = [leaderboard(pool(groups, mode), coverage=True, medals=True) for mode in ("Batch", "Realtime", "Dictation")]
    render(ROOT / "README.md", full, args.check)
    render(HERE / "README.md", [panels(groups)], args.check)
    print(f"Verified {sum(map(len, groups.values()))} rows, {len(groups)} panels and 3 pooled tables.")


if __name__ == "__main__":
    main()
