"""Evidence-bearing candidates for a restricted, single-assertion English excerpt."""

import re

# Explicit concept inventory prevents a greedy expression from absorbing another fact.
CONCEPT = r"(?P<concept>chest pain|fever|cough|asthma|diabetes|pneumonia|rash|arm pain|leg pain)"
PATTERNS = (
    ("question_answer", rf"(?:any|do you have) {CONCEPT}\s*\?\s*(?P<value>yes|no)"),
    ("polarity", rf"(?P<value>no|denies|reports|has) {CONCEPT}"),
    ("certainty", rf"(?P<value>possible|probable|confirmed) {CONCEPT}"),
    (
        "experiencer",
        rf"(?P<value>the patient|her mother|his mother|her father|his father) has {CONCEPT}",
    ),
    ("time", rf"(?P<value>history of|currently has) {CONCEPT}"),
    ("side", r"(?P<value>left|right|bilateral) (?P<concept>arm pain|leg pain)"),
    (
        "medication_action",
        r"(?P<value>start|stop|continue|hold) (?P<concept>metformin|lisinopril|warfarin)",
    ),
)
PATTERNS = [(kind, re.compile(p, re.I)) for kind, p in PATTERNS]
VALUES = {
    "no": "absent",
    "denies": "absent",
    "has": "present",
    "reports": "present",
    "yes": "present",
    "her mother": "mother",
    "his mother": "mother",
    "her father": "father",
    "his father": "father",
}


def extract(text):
    text = " ".join(text.strip().split()).rstrip(".!").strip()
    for kind, pattern in PATTERNS:
        match = pattern.fullmatch(text)
        if match:
            value = match["value"].lower()
            return {
                "kind": kind,
                "concept": match["concept"].lower(),
                "value": VALUES.get(value, value),
                "evidence": match.group(0),
            }
    return None


def compare(reference, prediction):
    ref, hyp = extract(reference), extract(prediction)
    status = "abstain"
    if ref and hyp and (ref["kind"], ref["concept"]) == (hyp["kind"], hyp["concept"]):
        status = "preserved" if ref["value"] == hyp["value"] else "changed"
    return {"status": status, "reference": ref, "prediction": hyp}
