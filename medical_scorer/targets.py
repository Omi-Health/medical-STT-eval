"""Verbatim retention of independently supplied, contiguous clinical reference spans."""

import re
from collections import Counter
import jiwer

TOKEN = re.compile(r"\d+(?:\.\d+)*|[^\W\d_]+(?:['’][^\W\d_]+)*|[%/+−-]", re.UNICODE)


def tokens(text):
    return [
        (m.start(), m.end(), m.group().replace("’", "'").replace("−", "-").casefold())
        for m in TOKEN.finditer(text)
    ]


def score(reference, prediction, spans):
    if not isinstance(spans, list):
        raise ValueError("targets must be a list")
    ref, hyp = tokens(reference), tokens(prediction)
    equal = {}
    if ref and spans:
        a = jiwer.process_words(
            " ".join(x[2] for x in ref), " ".join(x[2] for x in hyp)
        )
        for op in a.alignments[0]:
            if op.type == "equal":
                for offset in range(op.ref_end_idx - op.ref_start_idx):
                    equal[op.ref_start_idx + offset] = op.hyp_start_idx + offset
    details, seen = [], set()
    for item in spans:
        if not isinstance(item, dict):
            raise ValueError("target must be an object")
        start, end, category, quote = (
            item.get(k) for k in ("start", "end", "category", "text")
        )
        if (
            type(start) is not int
            or type(end) is not int
            or not 0 <= start < end <= len(reference)
        ):
            raise ValueError("invalid half-open character offsets")
        if (
            not isinstance(category, str)
            or not category.strip()
            or reference[start:end] != quote
        ):
            raise ValueError("target category or verbatim reference quote invalid")
        if (start, end, category) in seen:
            raise ValueError("duplicate target occurrence and category")
        seen.add((start, end, category))
        positions = [i for i, (a, b, _) in enumerate(ref) if a < end and b > start]
        if not positions or ref[positions[0]][0] < start or ref[positions[-1]][1] > end:
            raise ValueError("target must contain complete evaluation tokens")
        aligned = [equal.get(i) for i in positions]
        kept = aligned[0] is not None and all(
            h == aligned[0] + j for j, h in enumerate(aligned)
        )
        details.append(dict(item, verbatim_retained=kept))
    return (
        Counter(
            target_reference=len(details),
            target_edited=sum(not x["verbatim_retained"] for x in details),
        ),
        details,
    )
