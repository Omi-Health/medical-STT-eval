from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
import json
import re


import numbers_en
import alignment as context_matcher
from clinical_canonicalizer import canonicalize_medical_tokens
from clinical_canonicalizer import REFERENCE_ONLY_TOKEN_MAP
from medical_terms_list import get_medical_terms, get_term_category
from text_normalizer import EnglishTextNormalizer

VERSION = "clinical-scorer-v2.0.1-candidate-en"
NORMALIZER = EnglishTextNormalizer()
# These are medication-related terms, not named medications. They remain in
# medical scoring and get their own category; none silently becomes an alias.
GENERIC_DRUG_CATEGORY = frozenset(
    {
        "antibiotic",
        "antibiotics",
        "antihistamine",
        "antihistamines",
        "antiinflammatories",
        "antiinflammatory",
        "emollients",
        "inhaler",
        "inhalers",
        "medication",
        "medications",
        "medicine",
        "medicines",
        "painkiller",
        "painkillers",
        "steroid",
        "steroids",
        "tablet",
        "tablets",
    }
)
NAMED_DRUGS = frozenset(
    t
    for t in get_medical_terms()
    if get_term_category(t) == "drugs" and t not in GENERIC_DRUG_CATEGORY
)
# These additional literal names were found reference-first, not selected from
# provider mistakes. Ingredient/brand identity is strict; no equivalence between
# brand/generic, soundalikes, or similar drug names is inferred.
ADDITIONAL_NAMES = frozenset(
    """levothyroxine|vitamin d|penicillin g|penicillin|crestor|empagliflozin|methotrexate|advil|xylometazoline|acetaminophen|reactine|claritin|stugeron|losartan|valsartan|ampicillin|ceftriaxone|meropenem|hydrocortisone|pantoprazole|glimepiride|gelusil|caffeine|microgynon|co-codamol|naproxen|clindamycin|nitrofurantoin|epipen|chlorphenamine|bactroban|melatonin|cocaine|rifampin|fentanyl|olmesartan|citalopram|rosuvastatin|insulin""".split(
        "|"
    )
)
# Exact reference product literals. Inclusion is NOT independent verification of
# spelling/brand identity. They are separately review-gated in the release check.
REFERENCE_PRODUCTS = frozenset(
    """romilast|romilas|glicotar|stugeron plus|xencox th|mrin m|flatulex|rockcef|alparazole|mcrotel|arident|avrax|dolo|pantop dsr|eno|volini|azoran|valcivir|nebicip|amlodac|telma""".split(
        "|"
    )
)
NAMED_DRUGS |= ADDITIONAL_NAMES
NAMED_DRUGS |= REFERENCE_PRODUCTS
NAMED_DRUGS -= set(REFERENCE_ONLY_TOKEN_MAP)


def _name_key(text):
    return re.sub(r"[\s-]+", " ", text.casefold()).strip()


NAME_LOOKUP = {_name_key(t): t for t in NAMED_DRUGS}
DRUG_PATTERN = re.compile(
    r"(?<!\w)(?:"
    + "|".join(
        re.escape(t).replace(r"\ ", r"[\s-]+").replace(r"\-", r"[\s-]+")
        for t in sorted(NAMED_DRUGS, key=len, reverse=True)
    )
    + r")(?!\w)",
    re.I,
)


def gold_reference(text: str) -> str:
    """Make existing frozen reference spelling errata explicit, not hyp aliases."""
    for wrong, right in REFERENCE_ONLY_TOKEN_MAP.items():
        text = re.sub(r"\b" + re.escape(wrong) + r"\b", right, text, flags=re.I)
    return text


def drug_spans(text: str) -> list[dict]:
    # Longest alternatives prevent penicillin G from becoming two mentions.
    return [
        {
            "key": NAME_LOOKUP[_name_key(m.group())],
            "start": m.start(),
            "end": m.end(),
            "raw": m.group(),
        }
        for m in DRUG_PATTERN.finditer(text)
    ]


def _surface(s: str) -> str:
    return r"\s+".join(re.escape(x) for x in s.split()).replace("/", r"\s*/\s*")


UNITS = {
    u: set(v)
    for u, v in json.loads((Path(__file__).with_name("units.json")).read_text()).items()
}
for u, variants in {
    "puff": ("puff", "puffs"),
    "tablet": ("tablet", "tablets"),
    "capsule": ("capsule", "capsules"),
    "drop": ("drop", "drops"),
    "spray": ("spray", "sprays"),
    "units": ("unit", "units"),
    "day": ("day", "days"),
    "week": ("week", "weeks"),
    "hour": ("hour", "hours"),
}.items():
    UNITS[u] = set(variants)
for canonical in list(UNITS):
    if "/" in canonical:
        UNITS[canonical].add(canonical.replace("/", " per ").lower())
UNITS["mmHg"].add("mm Hg")
UNITS["fL"] = {"fL", "femtoliter", "femtoliters", "femtolitre", "femtolitres"}
for unit, stems, denominator in [
    ("mg/dL", ["mg", "milligram", "milligrams"], "dl"),
    ("g/dL", ["g", "gram", "grams"], "dl"),
    ("ng/dL", ["ng", "nanogram", "nanograms"], "dl"),
    ("mcg/L", ["mcg", "ug", "µg", "microgram", "micrograms"], "l"),
]:
    for stem in stems:
        UNITS[unit].update(
            {
                stem + "/" + denominator,
                stem + " " + denominator,
                stem + " per " + denominator,
            }
        )
    # Compact letter-only clinical abbreviations (e.g. GDL), not fuzzy matches.
    UNITS[unit].add(unit.replace("/", "").lower())
ALIASES = {
    numbers_en._unit_key(alias): unit
    for unit, values in UNITS.items()
    for alias in values
}
UNIT_BODY = "|".join(
    _surface(x)
    for x in sorted((x for v in UNITS.values() for x in v), key=lambda x: (-len(x), x))
)
UNIT = re.compile(r"(?<![a-z])(?:" + UNIT_BODY + r")(?![a-z])", re.I)
VOCAB = "|".join(sorted(numbers_en.number_vocabulary("en"), key=len, reverse=True))
# Retain the WHOLE digit run so extraction cannot restart at the final `5`.
DIGITS = r"[+−-]?(?:\d+(?:[.,\u00a0\' ]\d+)*|[.,]\d+)"
FRACTIONS = {
    "half": "0.5",
    "half a": "0.5",
    "a half": "0.5",
    "one half": "0.5",
    "quarter": "0.25",
    "a quarter": "0.25",
    "one quarter": "0.25",
    "one and a half": "1.5",
}
WORDS = (
    r"(?:"
    + "|".join(sorted(FRACTIONS, key=len, reverse=True))
    + r"|"
    + VOCAB
    + r")(?:[\s-]+(?:"
    + VOCAB
    + r")){0,11}"
)
VULGAR_FRACTIONS = {"½": Decimal("0.5"), "¼": Decimal("0.25"), "¾": Decimal("0.75")}
VULGAR_NUMBER = r"[+−-]?(?:\d+\s*)?[½¼¾]"
NUMBER_AT_END = re.compile(
    r"(?<![\w.])(?P<number>"
    + VULGAR_NUMBER
    + "|"
    + DIGITS
    + "|"
    + WORDS
    + r")\s*(?:[-‐‑]\s*)?$",
    re.I,
)
ATTACHED_AT_END = re.compile(
    r"(?P<identifier>[a-z]+)(?P<number>\d+(?:\.\d+)?)\s*$", re.I
)


@dataclass(frozen=True)
class Fact:
    start: int
    end: int
    raw: str
    raw_number: str
    raw_unit: str
    value: str | None
    unit: str
    anchor: str | None
    issue: str | None = None


def parse_digits(raw: str) -> tuple[str | None, str | None]:
    """No value from a partial numeric token; no decimal inference from spaces."""
    raw = raw.replace("\u00a0", " ").replace("−", "-").strip()
    if re.search(r"\s", raw):
        # An explicit grouped integer is unambiguous, unlike `0 5` or `1 37`.
        if not re.fullmatch(r"[+-]?[1-9]\d{0,2}(?: \d{3})+(?:\.\d+)?", raw):
            return None, "ambiguous_spaced_number"
        raw = raw.replace(" ", "")
    if "," in raw:
        if not re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:,\d{3})+(?:\.\d+)?", raw):
            return None, "ambiguous_comma_number"
        raw = raw.replace(",", "")
    if "'" in raw:
        if not re.fullmatch(r"[+-]?[1-9]\d{0,2}(?:\'\d{3})+(?:\.\d+)?", raw):
            return None, "ambiguous_apostrophe_number"
        raw = raw.replace("'", "")
    try:
        return numbers_en._format_decimal(Decimal(raw)), None
    except Exception:
        return None, "unparseable_number"


def parse_vulgar_number(raw: str) -> str:
    text = raw.replace("−", "-").strip()
    prefix = text[:-1].strip()
    sign = Decimal(-1) if prefix.startswith("-") else Decimal(1)
    whole = prefix.lstrip("+-").strip()
    return numbers_en._format_decimal(
        sign * (Decimal(whole or "0") + VULGAR_FRACTIONS[text[-1]])
    )


def parse_number_words_strict(raw: str) -> tuple[str | None, str | None]:
    """Reject digit-by-digit/stacked words instead of summing them as a dose."""
    text = re.sub(r"[ -]+", " ", raw.casefold()).strip()
    if text in FRACTIONS:
        return FRACTIONS[text], None
    one = r"(?:one|two|three|four|five|six|seven|eight|nine)"
    small = (
        r"(?:zero|"
        + one
        + r"|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?: "
        + one
        + r")?)"
    )
    hundred = r"(?:" + one + r" hundred(?: (?:and )?" + small + r")?|" + small + r")"
    integer = (
        r"(?:" + hundred + r" thousand(?: (?:and )?" + hundred + r")?|" + hundred + r")"
    )
    if not re.fullmatch(
        integer + r"(?: point (?:zero|" + one + r")(?: (?:zero|" + one + r"))*)?", text
    ):
        return None, "ambiguous_number_word_sequence"
    value = numbers_en.parse_number_words(numbers_en.WORD.findall(text), "en")
    return (
        (numbers_en._format_decimal(value), None)
        if value is not None
        else (None, "unparseable_number_words")
    )


def _anchor(text: str, start: int) -> str | None:
    prefix = text[max(0, start - 90) : start]
    prefix = re.split(r"[.;!?\n]", prefix)[-1]
    matches = list(DRUG_PATTERN.finditer(prefix))
    if not matches or len(prefix[matches[-1].end() :].split()) > 7:
        return None
    return NAME_LOOKUP[_name_key(matches[-1].group())]


def extract(text: str) -> dict:
    facts, issues = [], []
    for unit_match in UNIT.finditer(text):
        # Slash suffixes cannot be discarded (5 mg/kg != 5 mg).
        unit = ALIASES[numbers_en._unit_key(unit_match.group())]
        suffix = text[unit_match.end() :].lstrip()
        bad_compound = False
        if suffix.startswith("/") or re.match(r"per\b", suffix, re.I):
            rest = (
                suffix[1:].lstrip() if suffix.startswith("/") else suffix[3:].lstrip()
            )
            # Slash-separated strengths (5mg/10mg) are separate events.
            if not re.match(r"\d", rest):
                bad_compound = True
        prefix = text[: unit_match.start()]
        found = NUMBER_AT_END.search(prefix)
        attached = None if found else ATTACHED_AT_END.search(prefix)
        if not found and not attached:
            continue  # "mg" in prose without a numeric value is not a fact.
        if bad_compound:
            issues.append(
                {
                    "code": "unsupported_compound_unit",
                    "start": unit_match.start(),
                    "raw": text[
                        max(0, unit_match.start() - 20) : unit_match.end() + 25
                    ],
                }
            )
            continue
        number = (found or attached).group("number")
        start = (found or attached).start("number")
        issue = None
        if attached:
            value, issue = None, "number_attached_to_identifier"
        elif any(char in VULGAR_FRACTIONS for char in number):
            value = parse_vulgar_number(number)
            issue = None
        elif re.search(r"\d", number):
            value, issue = parse_digits(number)
        else:
            cleaned_words = re.sub(r"^and\s*", "", number.casefold()).strip()
            if not cleaned_words:
                continue
            if (
                re.search(r"\band\b", cleaned_words, re.I)
                and not re.search(
                    r"\b(?:hundred|thousand|million)\b", cleaned_words, re.I
                )
                and cleaned_words not in FRACTIONS
            ):
                value, issue = None, "ambiguous_coordinated_number_words"
            else:
                value, issue = parse_number_words_strict(cleaned_words)
        # A parser must not accept only the upper end of a dose range.
        preceding = text[max(0, start - 80) : start]
        if re.search(
            r"\b(?:up to|at most|less than|more than)\s*$", preceding, re.I
        ) or re.search(
            r"(?:\d+|"
            + VOCAB
            + r")\s*[-–—]\s*$|(?:\d+|"
            + VOCAB
            + r")[\s-]+(?:to|through)[\s-]*$",
            preceding,
            re.I,
        ):
            value, issue = None, "range_requires_annotation"
        if re.search(r"\d\s*/\s*$", preceding):
            value, issue = None, "fraction_or_combination_requires_annotation"
        if re.search(r"(?:\d+|" + VOCAB + r")\s+and\s*$", preceding, re.I):
            value, issue = None, "ambiguous_coordinated_number"
        fact = Fact(
            start,
            unit_match.end(),
            text[start : unit_match.end()],
            number,
            unit_match.group(),
            value,
            unit,
            _anchor(text, start),
            issue,
        )
        facts.append(fact)
        if issue:
            issues.append({"code": issue, "start": start, "raw": fact.raw})
    return {"facts": [asdict(f) for f in facts], "issues": issues}


def quantity(fact: dict) -> tuple[Decimal, str] | None:
    if fact["value"] is None:
        return None
    value, unit = Decimal(fact["value"]), fact["unit"]
    # Exact, dimension-preserving conversions. Denominators remain explicit.
    for stem, factor in [
        ("mcg", Decimal(".001")),
        ("ng", Decimal(".000001")),
        ("mg", Decimal(1)),
        ("g", Decimal(1000)),
    ]:
        if unit == stem or unit.startswith(stem + "/"):
            return value * factor, "mg" + unit[len(stem) :]
    if unit == "L":
        return value * 1000, "mL"
    if unit in {"day", "week", "hour"}:
        return (
            value
            * {"day": Decimal(24), "week": Decimal(168), "hour": Decimal(1)}[unit],
            "hour",
        )
    return value, unit


@lru_cache(maxsize=1)
def clinical_vocabulary():
    return json.loads(Path(__file__).with_name("clinical_vocabulary.json").read_text())
