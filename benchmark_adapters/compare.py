"""Paired dictation results against a fixed reference view. Offline, with no ASR calls."""

import argparse
from collections import Counter
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "medical_scorer"))
from score import score_pair, summary

WORD = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
MARK = re.compile(r"\n(?:[ \t]*\n)+|\n|:")


def anchors(text):
    """Layout events sit between two words (or at a document edge)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    words = []
    marks = []
    end = 0
    for token in WORD.finditer(text):
        marks.extend(
            (len(words), m.group()) for m in MARK.finditer(text[end : token.start()])
        )
        words.append(token.group().casefold())
        end = token.end()
    marks.extend((len(words), m.group()) for m in MARK.finditer(text[end:]))
    return words, Counter(
        (pos, "colon" if mark == ":" else "newline" if mark == "\n" else "paragraph")
        for pos, mark in marks
    )


def layout(ref, hyp):
    words, gold = anchors(ref)
    pred, actual = anchors(hyp)
    matched = {-1: -1, len(words): len(pred)}
    for a, b, n in SequenceMatcher(
        None, words, pred, autojunk=False
    ).get_matching_blocks():
        matched.update((a + i, b + i) for i in range(n))
    out = Counter(
        layout_reference=sum(gold.values()), layout_predicted=sum(actual.values())
    )
    for (offset, kind), n in gold.items():
        left, right = matched.get(offset - 1), matched.get(offset)
        if left is not None and right == left + 1:
            out["layout_correct"] += min(n, actual[right, kind])
    return out


def measure(reference, text, row):
    # A spoken reference keeps command words; words in a formatted reference are already rendered.
    counts = score_pair(
        reference, text, branded_drug_context=row.get("branded_drug_context", False)
    )
    if row.get("reference_form") == "formatted":
        counts.update(layout(reference, text))
    return counts


def compact(counts):
    s = summary(counts)
    den = counts["layout_reference"] + counts["layout_predicted"]
    return {
        "n": counts["recordings"],
        "words": counts["reference_words"],
        "wer": s["word_error_pct"],
        "word_errors": s["word_errors"],
        "drug_edits": s["drug_errors"],
        "drug_mentions": counts["drug_reference"],
        "dose_misses": counts["bdose_miss"],
        "dose_mentions": counts["bdose_ref"],
        "negations_dropped": counts["neg_dropped"],
        "layout_reference": counts["layout_reference"],
        "layout_predicted": counts["layout_predicted"],
        "layout_correct": counts["layout_correct"],
        "layout_f1": 2 * counts["layout_correct"] / den if den else None,
    }


def main():
    opts = argparse.ArgumentParser(description=__doc__)
    for name in ("references", "baseline", "candidate"):
        opts.add_argument(name, type=Path)
    a = opts.parse_args()

    def read(path):
        rows = [json.loads(s) for s in path.open() if s.strip()]
        table = {(r["dataset"], r["id"]): r for r in rows}
        if len(table) != len(rows):
            raise ValueError("duplicate dataset/id")
        return table

    refs, base, test = map(read, (a.references, a.baseline, a.candidate))
    counts = [Counter(), Counter()]

    def usable(r):
        return (
            r is not None
            and isinstance(r.get("prediction"), str)
            and r.get("status") in {"ok", "empty"}
            and bool(r["prediction"].strip()) == (r["status"] == "ok")
            and not r.get("error")
        )

    for key, r in refs.items():
        if usable(base.get(key)) and usable(test.get(key)):
            for c, p in zip(counts, (base, test)):
                c.update(measure(r["reference"], p[key]["prediction"], r))
    print(
        json.dumps(
            {
                "expected": len(refs),
                "matched": counts[0]["recordings"],
                "baseline": compact(counts[0]),
                "candidate": compact(counts[1]),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
