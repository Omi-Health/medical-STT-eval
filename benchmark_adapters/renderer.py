"""Render spoken layout commands at sentence boundaries on a saved English transcript."""

import re

_CMD = r"(?i:(?:new|next)\s+(?:line|paragraph))"
_PER = r"(?i:period|full\s+stop)"


def _dictation(t):
    def lay(cmd):
        return "\n\n" if "paragraph" in cmd.lower() else "\n"

    pat = re.compile(
        r"(^|[.!?:])\s*(?:"
        + _PER
        + r"\s*[.,]?\s*)?("
        + _CMD
        + r")\s*[.,:;]?\s*(?=[A-Z]|$)"
    )

    def sub(m):
        lead = m.group(1) or ""
        if lead == "" and m.start() != 0:
            return m.group(0)
        return (lead if lead else "") + lay(m.group(2))

    n = pat.sub(sub, t)
    n2 = re.sub(r"([.!?])\s*" + _PER + r"\s*[.]?\s*(?=$|\n)", r"\1", n)
    n2 = re.sub(r"([.!?])\s*(?:Period|Full stop)\b[.,]\s+(?=[A-Z])", r"\1 ", n2)
    return re.sub(r"[ \t]+\n", "\n", n2)


def _dictation2(t, brackets=True):
    t = _dictation(t)
    t = re.sub(
        r"([.!?:,;])\s*(" + _CMD + r")\b\s*[.,:;]?\s*(?=$|[A-Z0-9(\"-])",
        lambda m: m.group(1) + ("\n\n" if "paragraph" in m.group(2).lower() else "\n"),
        t,
    )
    t = re.sub(r"([.!?])\s*" + _PER + r"\b\s*[.,]?(?=\s*(?:$|\n))", r"\1", t)
    t = re.sub(r"([.!?])\s*" + _PER + r"\b\s*[.,](?=\s+[A-Z(\"])", r"\1", t)
    if not brackets:
        return re.sub(r"[ \t]+\n", "\n", t)
    t = re.sub(r"\bopen\s+(?:parenthesis|parentheses|bracket)\b\s*", "(", t, flags=re.I)
    t = re.sub(
        r"\s*\bclose\s+(?:parenthesis|parentheses|bracket)\b", ")", t, flags=re.I
    )
    t = re.sub(
        r"\bopen\s+(?:quote|quotation|quotes)(?:\s+marks?)?\b\s*", '"', t, flags=re.I
    )
    t = re.sub(
        r"\s*\bclose\s+(?:quote|quotation|quotes)(?:\s+marks?)?\b", '"', t, flags=re.I
    )
    return re.sub(r"[ \t]+\n", "\n", t)


def format_dictation(text, brackets=True):
    """brackets=True: original rule. 'paired': spoken brackets / quotes are rendered only when an open and a matching close are both present. False: never."""
    if not text:
        return text
    t = text
    if brackets == "paired":
        brackets = bool(
            re.search(
                r"\bopen\s+(?:parenthesis|parentheses|bracket)\b.*\bclose\s+(?:parenthesis|parentheses|bracket)\b",
                t,
                re.I | re.S,
            )
            or re.search(r"\bopen\s+quot\w*\b.*\bclose\s+quot\w*\b", t, re.I | re.S)
        )
    for _ in range(4):
        n = _dictation2(t, brackets)
        if n == t:
            break
        t = n
    return t
