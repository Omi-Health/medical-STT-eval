"""Map publisher labels to exact half-open character spans in the selected reference."""
import json

from targets import tokens


def project(row):
    text = row["reference"]
    words = tokens(text)
    surfaces = [w[2] for w in words]
    starts, ends = {w[0] for w in words}, {w[1] for w in words}
    spans = {}
    exclusions = []

    def add(start, end, kind, quote):
        if type(start) is not int or type(end) is not int or not 0 <= start < end <= len(text) or text[start:end] != quote:
            raise ValueError("publisher target offsets disagree with reference")
        if start not in starts or end not in ends:
            exclusions.append(dict(category=kind, text=quote, start=start, end=end, reason="not_token_aligned"))
            return
        spans[start, end, kind] = dict(start=start, end=end, category=kind, text=quote)

    if "source_entities" in row:
        entities = row["source_entities"]
        if isinstance(entities, str):
            entities = json.loads(entities)
        for quote, category, sites in entities:
            for start, end in sites:
                add(start, end, category, quote)
    for field, category in (("target_terms", "medical_term"), ("formatting_terms", "formatting_term")):
        phrases = row.get(field, [])
        if not isinstance(phrases, list) or not all(isinstance(p, str) and p.strip() for p in phrases):
            raise ValueError(f"{field} must be a list of nonempty phrases")
        for phrase in sorted(set(phrases)):
            needle = [w[2] for w in tokens(phrase)]
            sites = [i for i in range(len(words) - len(needle) + 1)
                     if surfaces[i:i + len(needle)] == needle] if needle else []
            if len(sites) != 1:
                reason = "ambiguous_repeated_phrase" if sites else "no_exact_token_occurrence"
                exclusions.append(dict(category=category, text=phrase, reason=reason, occurrences=len(sites)))
                continue
            for i in sites:
                start, end = words[i][0], words[i + len(needle) - 1][1]
                add(start, end, category, text[start:end])
    return [spans[k] for k in sorted(spans)], exclusions
