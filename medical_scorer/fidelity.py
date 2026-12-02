"""English ASR input conventions for the reference scorer. No semantic paraphrase expansion."""

import re

PROFILE = "omi-medical-asr-en-reference-v1"
DICTATION_COMMANDS = (
    (r"\n\s*\n", "new paragraph"),
    (r"\n", "new line"),
    (r"(?<=[A-Za-z0-9)])\.(?=\s|$)", "period"),
    (r",(?=\s|$)", "comma"),
    (r":(?=\s|$)", "colon"),
    (r";(?=\s|$)", "semicolon"),
)
# In command dictation a literal "colon" may be an anatomical word or a spoken
# delimiter. Score supported anatomy, count clearly introduced commands and
# expose every remaining literal as an abstention. A colon glyph is punctuation.
COLON = re.compile(r"\bcolon\b", re.I)
ANATOMY_LEFT = re.compile(
    r"\b(?:ascending|descending|transverse|sigmoid|left|right|proximal|distal|entire|the|her|his|my|your)\s+$",
    re.I,
)
ANATOMY_RIGHT = re.compile(
    r"^\s+(?:cancers?|carcinomas?|polyps?|masses|mass|lesions?|wall|biops(?:y|ies)|resection|surgery|disease|perforation|obstruction|screening|adenoma|appears|was|is)\b",
    re.I,
)
HEADER_LEFT = re.compile(
    r"\b(?:assessment|subjective|objective|plan|complaint|impression|findings|indication|technique|comparison|disposition|medications|systems|diagnosis|history|examination|procedure)\s+$",
    re.I,
)


def dictation_anatomy(text):
    counts = {"anatomy": 0, "command": 0, "ambiguous": 0}

    def classify(match):
        left, right = (
            text[max(0, match.start() - 45) : match.start()],
            text[match.end() : match.end() + 45],
        )
        if ANATOMY_LEFT.search(left) or ANATOMY_RIGHT.match(right):
            counts["anatomy"] += 1
            return match.group()
        confidence = "command" if HEADER_LEFT.search(left) else "ambiguous"
        counts[confidence] += 1
        return ":"

    return COLON.sub(classify, text), counts


BP = re.compile(r"\bbp\b(?=\s*[:=]?\s*\d{2,3}\s*/\s*\d{2,3}\b)", re.I)
HR = re.compile(r"\bhr\b(?=\s*[:=]?\s*\d{2,3}\b)", re.I)
O2 = re.compile(r"\bo2\s+sat\b(?=\s*[:=]?\s*\d{1,3}\s*%)", re.I)


def spoken(text):
    for pattern, word in DICTATION_COMMANDS:
        text = re.sub(pattern, " " + word + " ", text)
    return " ".join(text.split())


def medical_text(text, dictation):
    if dictation:
        text = dictation_anatomy(text)[0]
    text = BP.sub("blood pressure", text)

    # HR also means hazard ratio and human resources. Require corroboration.
    def heart_rate(match):
        left = text[max(0, match.start() - 70) : match.start()]
        right = text[match.end() : match.end() + 65]
        if (
            re.match(r"\s*[:=]?\s*\d{2,3}\s*(?:bpm|beats per minute)\b", right, re.I)
            or re.search(r"\b(?:vitals|blood pressure)\b[^.!?;]*$", left, re.I)
            or re.match(
                r"\s*[:=]?\s*\d{2,3}\s*(?:,|comma)\s*(?:o2 sat|oxygen saturation)\b",
                right,
                re.I,
            )
        ):
            return "heart rate"
        return match.group()

    return O2.sub("oxygen saturation", HR.sub(heart_rate, text))
