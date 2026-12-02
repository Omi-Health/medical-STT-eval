"""Deterministic quantity comparison, isolated from the frozen website scorer.

No decimal inference from spaces, fuzzy drugs or output-dependent gold edits.
Scalar, range and bound semantics remain distinct. Ref exclusions are abstentions.
"""

from __future__ import annotations
from collections import Counter
from decimal import Decimal
import re

import clinical_core as old
from clinical_scorer import short_unit_in_medication_clause

VERSION = "quantity-scorer-v3.0.0-en"
UNITS = {k: set(v) for k, v in old.UNITS.items()}
UNITS.update(
    {
        "degF": {"°f", "° f", "degrees fahrenheit", "degree fahrenheit", "fahrenheit"},
        "degC": {"°c", "° c", "degrees celsius", "degree celsius", "celsius"},
        "INR": {"inr"},
        "ratio": {"ratio"},
    }
)
UNITS.setdefault("units", set()).add("u")
ALIASES = {old.numbers_en._unit_key(v): k for k, vs in UNITS.items() for v in vs}
UNIT = re.compile(
    r"(?<![a-z])(?:"
    + "|".join(
        old._surface(v)
        for v in sorted(
            {v for vs in UNITS.values() for v in vs}, key=lambda x: (-len(x), x)
        )
    )
    + r")(?![a-z])",
    re.I,
)
MIXED = r"[+−-]?\d+\s+\d+\s*/\s*\d+"
FRACTION = r"[+−-]?\d+\s*/\s*\d+"
MIXED_HALF = (
    r"(?:\d+|(?:"
    + old.VOCAB
    + r")(?:[ -]+(?:"
    + old.VOCAB
    + r")){0,8})\s+and\s+(?:a\s+|one\s+)?(?:half|quarter)"
)
N = (
    r"(?:"
    + MIXED_HALF
    + "|"
    + MIXED
    + "|"
    + FRACTION
    + "|"
    + old.VULGAR_NUMBER
    + "|"
    + old.DIGITS
    + "|"
    + old.WORDS
    + ")"
)
NUMBER_END = re.compile(r"(?<![\w.])(?P<number>" + N + r")\s*(?:[-‐‑]\s*)?$", re.I)
RANGE_END = re.compile(
    r"(?<![\w.])(?P<lo>" + N + r")\s*(?:to|through|[–—-])\s*(?P<hi>" + N + r")\s*$",
    re.I,
)
REPEAT_RANGE_END = re.compile(
    r"(?<![\w.])(?P<lo>"
    + N
    + r")\s+to\s+(?P<hi>"
    + N
    + r")\s*,\s*(?P<repeat>"
    + N
    + r")\s*$",
    re.I,
)
BOUND_END = re.compile(
    r"(?P<operator><=|>=|≤|≥|<|>|\b(?:up to|at most|no more than|less than|more than|greater than|at least|over|under))\s*$",
    re.I,
)
BOUND = {
    "<=": "le",
    "≤": "le",
    "up to": "le",
    "at most": "le",
    "no more than": "le",
    ">=": "ge",
    "≥": "ge",
    "at least": "ge",
    "<": "lt",
    "less than": "lt",
    "under": "lt",
    ">": "gt",
    "greater than": "gt",
    "more than": "gt",
    "over": "gt",
}
TIME = {"day", "week", "hour"}
DOSE = {
    "mg",
    "g",
    "mcg",
    "ng",
    "mL",
    "L",
    "IU",
    "units",
    "puff",
    "tablet",
    "capsule",
    "drop",
    "spray",
    "mg/kg",
    "mg/kg/day",
    "IU/kg/dose",
}


def scalar(text, unit=None):
    text = text.strip().replace("−", "-")
    m = re.fullmatch(r"(.+?)\s+and\s+(?:a\s+|one\s+)?(half|quarter)", text, re.I)
    if m:
        whole, issue = scalar(m[1], unit)
        if issue:
            return None, issue
        value = Decimal(whole)
        fraction = Decimal(".5") if m[2].lower() == "half" else Decimal(".25")
        return str(value - fraction if value < 0 else value + fraction), None
    m = re.fullmatch(r"([+-]?\d+)\s+(\d+)\s*/\s*(\d+)", text)
    if m:
        if unit not in TIME:
            return None, "mixed_fraction_requires_context"
        whole, a, b = m.groups()
        if int(b) == 0 or int(a) >= int(b):
            return None, "invalid_mixed_fraction"
        value = Decimal(abs(int(whole))) + Decimal(a) / Decimal(b)
        return str(-value if whole.startswith("-") else value), None
    m = re.fullmatch(r"([+-]?\d+)\s*/\s*(\d+)", text)
    if m:
        a, b = m.groups()
        if (
            unit not in {"tablet", "capsule", "puff", "drop", "spray"}
            or abs(int(a)) >= int(b)
            or int(b) == 0
        ):
            return None, "fraction_or_combination_ambiguous"
        return str(Decimal(a) / Decimal(b)), None
    if re.fullmatch(old.VULGAR_NUMBER, text):
        return old.parse_vulgar_number(text), None
    if re.search(r"\d", text):
        return old.parse_digits(text)
    return old.parse_number_words_strict(re.sub(r"^and\s+", "", text, flags=re.I))


def category(unit, text, start):
    if unit in TIME:
        return "time_other"
    if unit in DOSE:
        return "medication_quantity"
    return "measurement"


def extract(text):
    result = []
    issues = []
    for u in UNIT.finditer(text):
        if u.group().lower() == "u" and (not short_unit_in_medication_clause(text, u.start()) or text[u.end():].startswith(("-", "/"))):
            continue
        unit = ALIASES[old.numbers_en._unit_key(u.group())]
        suffix = text[u.end() :].lstrip()
        if re.match(r"(?:/|per\b)\s*[^\d\s]", suffix, re.I):
            issues.append(
                {
                    "code": "unsupported_compound_unit",
                    "start": u.start(),
                    "end": u.end(),
                }
            )
            continue
        prefix = text[: u.start()]
        repeated = REPEAT_RANGE_END.search(prefix)
        rm = repeated or RANGE_END.search(prefix)
        nm = NUMBER_END.search(prefix)
        if not nm:
            continue
        if nm["number"].strip().lower() in {"and", "point"}:
            continue
        relation = "eq"
        issue = None
        if rm:
            lo, a = scalar(rm["lo"], unit)
            hi, b = scalar(rm["hi"], unit)
            if a or b:
                issue = a or b
            elif Decimal(lo) > Decimal(hi):
                issue = "descending_range_or_transition"
            if repeated:
                repeat, problem = scalar(repeated["repeat"], unit)
                if problem or hi is None or Decimal(repeat) != Decimal(hi):
                    issue = "inconsistent_repeated_range_endpoint"
            values = [lo, hi]
            start = rm.start("lo")
            relation = "range"
        else:
            value, issue = scalar(nm["number"], unit)
            values = [value]
            start = nm.start("number")
            bound = BOUND_END.search(text[:start])
            if bound:
                # "over three days" can mean DURING, not MORE THAN. This
                # quantity panel leaves that temporal qualifier unasserted.
                if not (
                    unit in TIME and bound["operator"].lower() in {"over", "under"}
                ):
                    relation = BOUND[bound["operator"].lower()]
                    start = bound.start("operator")
        # Do not accept the tail of an identifier or unsupported expression.
        preceding = text[max(0, start - 12) : start]
        if re.search(r"\w$", preceding) and start and text[start - 1].isalnum():
            issue = "number_attached_to_identifier"
        if unit in {"tablet", "capsule"}:
            left = text[:start]
            drugs = list(old.DRUG_PATTERN.finditer(left))
            direct_product = bool(drugs and not left[drugs[-1].end() :].strip())
            product_description = bool(
                re.search(
                    r"\b(?:is|contains|belongs)\b", text[u.end() : u.end() + 32], re.I
                )
                and not re.search(
                    r"\b(?:take|taking|give|using|use|of|half|quarter)\s*$",
                    text[max(0, start - 25) : start],
                    re.I,
                )
            )
            # "Brand 650 tablet" names a presentation; it does not assert
            # 650 tablets or give permission to invent the omitted mg unit.
            if direct_product or product_description:
                issue = "product_strength_without_explicit_unit"
        result.append(
            {
                "start": start,
                "end": u.end(),
                "raw": text[start : u.end()],
                "values": values,
                "relation": relation,
                "unit": unit,
                "anchor": old._anchor(text, start),
                "category": category(unit, text, start),
                "issue": issue,
            }
        )
    return {"facts": result, "issues": issues}


def signature(f):
    if f.get("issue") or any(v is None for v in f["values"]):
        return None
    return f["relation"], tuple(
        old.quantity({"value": v, "unit": f["unit"]}) for v in f["values"]
    )


def same(a, b):
    sa, sb = signature(a), signature(b)
    if sa is None or sb is None or sa != sb:
        return False
    # Drug identity is a separate metric. Do not turn a correct 10 mg into a
    # numeric error merely because the medication name is wrong.
    return True


def score(reference_facts, hypothesis_facts):
    # A reference whose quantity cannot be parsed gives no ground truth for
    # judging a model. Keep the slot to avoid shifting adjacent drug doses.
    a = [
        (
            dict(f, excluded=f.get("issue") or "unparseable_reference")
            if not f.get("excluded") and signature(f) is None
            else f
        )
        for f in reference_facts
    ]
    b = hypothesis_facts
    n, m = len(a), len(b)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    back = {}
    for i in range(1, n + 1):
        dp[i][0] = dp[i - 1][0] + (0 if a[i - 1].get("excluded") else 1)
        back[i, 0] = "missing"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0, j] = "extra"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            # Unscored reference slots remain in the alignment; they do not
            # become easy correct events or force their hypothesis into extras.
            excluded = a[i - 1].get("excluded")
            cost = (
                (0 if a[i - 1]["unit"] == b[j - 1]["unit"] else 1)
                if excluded
                else (0 if same(a[i - 1], b[j - 1]) else 1)
            )
            dp[i][j], back[i, j] = min(
                [
                    (dp[i - 1][j - 1] + cost, "pair"),
                    (dp[i - 1][j] + (0 if excluded else 1), "missing"),
                    (dp[i][j - 1] + 1, "extra"),
                ],
                key=lambda x: x[0],
            )
    ops = []
    i, j = n, m
    while i or j:
        op = back[i, j]
        if op == "pair":
            ref, hyp = a[i - 1], b[j - 1]
            ops.append(
                {
                    "op": op,
                    "reference": ref,
                    "hypothesis": hyp,
                    "correct": False if ref.get("excluded") else same(ref, hyp),
                }
            )
            i -= 1
            j -= 1
        elif op == "missing":
            ops.append(
                {"op": op, "reference": a[i - 1], "hypothesis": None, "correct": False}
            )
            i -= 1
        else:
            ops.append(
                {"op": op, "reference": None, "hypothesis": b[j - 1], "correct": False}
            )
            j -= 1
    ops.reverse()
    counts = Counter()
    for op in ops:
        ref, hyp = op["reference"], op["hypothesis"]
        if ref and not ref.get("excluded"):
            counts["reference"] += 1
            counts["correct"] += op["correct"]
            counts["missing"] += hyp is None
            counts["changed_or_unverifiable"] += hyp is not None and not op["correct"]
            if hyp and not op["correct"]:
                counts[
                    "unverifiable_prediction" if signature(hyp) is None else "changed"
                ] += 1
            if (
                hyp
                and op["correct"]
                and ref.get("anchor")
                and hyp.get("anchor")
                and ref["anchor"] != hyp["anchor"]
            ):
                counts["drug_binding_mismatch_candidates"] += 1
        elif ref:
            counts["excluded_reference"] += 1
        else:
            counts["extra_candidates"] += 1
    return dict(counts), ops
