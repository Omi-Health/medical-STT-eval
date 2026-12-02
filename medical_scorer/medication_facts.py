import re
from collections import Counter
import jiwer
import clinical_scorer as c
from fact_normalizer.normalizer import EnglishTextNormalizer

_wn = EnglishTextNormalizer()
UNIT = {
    "mg": "mg",
    "milligram": "mg",
    "milligrams": "mg",
    "mcg": "mcg",
    "microgram": "mcg",
    "micrograms": "mcg",
    "ml": "ml",
    "millilitre": "ml",
    "millilitres": "ml",
    "milliliter": "ml",
    "milliliters": "ml",
    "g": "g",
    "gram": "g",
    "grams": "g",
    "unit": "units",
    "units": "units",
    "percent": "%",
    "%": "%",
    "mmol": "mmol",
    "kg": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "tablet": "tab",
    "tablets": "tab",
    "puff": "puff",
    "puffs": "puff",
    "drop": "drop",
    "drops": "drop",
    "mmhg": "mmhg",
    "l": "l",
    "litre": "l",
    "litres": "l",
    "liter": "l",
    "liters": "l",
}
DRUGISH = re.compile(
    r"^[a-z]{4,}(?:pril|sartan|olol|statin|prazole|mycin|cillin|floxacin|azole|dipine|formin|gliptin|flozin|parin|xaban|oxetine|azepam|zolam|setron|profen|caine|mab|nib|vir|cycline|sone|solone|thiazide|semide|lukast|terol|tropium|dronate|triptan|codone|morphone|pentin|gabalin|zepine|trigine|tiracetam)$"
)
BRAND = re.compile(
    r"\b([A-Z][A-Za-z]{3,})(?:[- ][A-Z0-9][A-Za-z0-9]*){0,2}? (?:\d[\d.]*\s?(?:mg|mcg|ml|gm|g)\b|Tablet|Capsule|Syrup|Injection|Suspension|Cream|Ointment|Drops|Gel|Inhaler)",
    re.I,
)
STOPB = set(
    "this that with each take used your these those when from which after before daily twice once oral eye skin nasal".split()
)
DRUGSET = {k[0] for k in c.patterns("drug") if len(k) == 1}


def toks(t):
    t = re.sub(r"(?<=\d)(?=(?:mg|mcg|ml|mmhg|kg|g|l)\b)", " ", _wn(t or ""), flags=re.I)
    return re.sub(r"(?<=\d)%", " %", t).split()


NUMBER = re.compile(r"\d+(?:[./]\d+)?")
UNIT_SHORTHAND = re.compile(r"(?<=\d)\s*[uU]\b(?![-/])")


def dose_tokens(text):
    # A numeric U is accepted only within a medication clause; U-100 is a strength label.
    def expand(match):
        if c.short_unit_in_medication_clause(text, match.start()):
            return " units"
        return match.group()
    return toks(UNIT_SHORTHAND.sub(expand, text))


def dose_events(words):
    return [(value, UNIT[unit]) for value, unit in zip(words, words[1:])
            if NUMBER.fullmatch(value) and unit in UNIT]


def bound_events(words, names):
    events = []
    for pos, drug in enumerate(words):
        if drug not in names:
            continue
        for i in range(pos + 1, min(pos + 9, len(words) - 1)):
            if words[i] in names:
                break
            if NUMBER.fullmatch(words[i]) and words[i + 1] in UNIT:
                events.append((drug, words[i], UNIT[words[i + 1]]))
                break
    return events


def reference_facts(reference, branded):
    words = dose_tokens(reference)
    wide = {w for w in words if DRUGISH.match(w)}
    if branded:
        wide.update(m.group(1).lower() for m in BRAND.finditer(reference)
                    if m.group(1).lower() not in STOPB)
    return {
        "numbers": [w for w in words if NUMBER.fullmatch(w)],
        "doses": dose_events(words),
        "drug_bound_doses": bound_events(words, DRUGSET | wide),
        "possible_drugs": sorted(wide),
        "frequency": FREQ(reference),
    }


def extras(ref, hyp, branded_drug_context, prepared=None, evidence=None):
    facts = prepared if prepared is not None else reference_facts(ref, branded_drug_context)
    words = dose_tokens(hyp)
    wide = set(facts["possible_drugs"])
    ref_doses = Counter(map(tuple, facts["doses"]))
    ref_bound = Counter(map(tuple, facts["drug_bound_doses"]))
    hyp_doses = Counter(dose_events(words))
    hyp_bound = Counter(bound_events(words, DRUGSET | wide))
    if evidence is not None:
        for name, gold, candidate in (("dose", ref_doses, hyp_doses), ("drug_bound_dose", ref_bound, hyp_bound)):
            evidence[name] = {"kept": sorted((gold & candidate).elements()),
                              "missing": sorted((gold - candidate).elements()),
                              "extra_candidates": sorted((candidate - gold).elements())}
    return Counter(
        num_ref=len(facts["numbers"]),
        num_miss=sum((Counter(facts["numbers"]) - Counter(words)).values()),
        dose_ref=sum(ref_doses.values()),
        dose_miss=sum((ref_doses - hyp_doses).values()),
        wdrug_ref=len(wide),
        wdrug_miss=len(wide - set(words)),
        bdose_ref=sum(ref_bound.values()),
        bdose_miss=sum((ref_bound - hyp_bound).values()),
    )


_F = [
    (r"\b(?:once|one time)\b", "x1"),
    (r"\b(?:twice|two times|bd|bid)\b", "x2"),
    (r"\b(?:three times|thrice|tds|tid)\b", "x3"),
    (r"\b(?:four times|qds|qid)\b", "x4"),
    (r"\bevery (\d+|other) (hours?|days?|weeks?)\b", None),
    (r"\b(?:daily|a day|per day|each day)\b", "day"),
    (r"\b(?:nightly|at night|at bedtime)\b", "night"),
    (r"\b(?:weekly|a week|per week)\b", "week"),
    (r"\b(?:monthly|a month|per month)\b", "month"),
    (r"\b(?:as needed|as required|prn)\b", "prn"),
]


def FREQ(t):
    # Frequency only with an explicit cadence. A bare x can mean many things.
    t = re.sub(r"\b([1-4])\s*[x×]\s*(?=daily\b|a day\b|per day\b)",
               lambda m: {"1": "once ", "2": "twice ", "3": "three times ", "4": "four times "}[m[1]], t, flags=re.I)
    t = " ".join(toks(t))
    out = []
    for pat, tag in _F:
        for m in re.finditer(pat, t):
            out.append((m.start(), tag or "q" + m.group(1) + m.group(2)[0]))
    return [x for _, x in sorted(out)]


def frequency(ref, hyp, prepared=None):
    fr = FREQ(ref) if prepared is None else prepared
    fh = FREQ(hyp)
    if not fr:
        return Counter(freq_ref=0, freq_err=0)
    aligned = jiwer.process_words(" ".join(fr), " ".join(fh))
    return Counter(freq_ref=len(fr), freq_err=aligned.substitutions + aligned.deletions)
