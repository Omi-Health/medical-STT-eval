from collections import Counter
import jiwer
import clinical_scorer as c

CUES = {
    "no",
    "not",
    "denies",
    "deny",
    "denied",
    "denying",
    "without",
    "never",
    "negative",
    "none",
    "nor",
    "neither",
    "nil",
    "absent",
    "nope",
    "nah",
}  # "cannot" now expands to "can not"; "nope" / "nah" are spellings of "no" (the clinical tokenizer does not fold them, v1's normaliser spelling did not matter there either)
WINDOW = 5
CONTR = {
    "dont": "do",
    "doesnt": "does",
    "didnt": "did",
    "isnt": "is",
    "arent": "are",
    "wasnt": "was",
    "werent": "were",
    "havent": "have",
    "hasnt": "has",
    "hadnt": "had",
    "cant": "can",
    "cannot": "can",
    "couldnt": "could",
    "wouldnt": "would",
    "shouldnt": "should",
    "wont": "will",
    "aint": "is",
    "neednt": "need",
    "mustnt": "must",
}


def med_positions(ops, side):
    return sorted(
        {
            o[side]["position"]
            for o in ops
            if o.get(side) and o[side].get("position") is not None
        }
    )


def expand(words):
    """Clinical-tokenizer words -> (expanded words, clinical index of each expanded word). Contractions and "cannot" become two words that keep the same clinical index."""
    out, at = [], []
    for i, w in enumerate(words):
        if w in CONTR:
            out += [CONTR[w], "not"]
            at += [i, i]
        else:
            out.append(w)
            at.append(i)
    return out, at


def negation(ref, hyp, m):
    """Returns Counter(neg_ref, neg_kept, neg_dropped, neg_added) and the dropped / added examples. Cues and medical-term positions both live in the clinical tokenizer's index space."""
    rw = c.mentions(ref, "medical", True)[0]
    hw = c.mentions(hyp, "medical", False, False)[
        0
    ]  # exactly the word lists c.score's operation positions refer to
    r, ra = expand(rw)
    h, ha = expand(hw)
    out = Counter()
    ex = []
    rp, hp = med_positions(m["operations"], "reference"), med_positions(
        m["operations"], "hypothesis"
    )
    assert all(p < len(rw) for p in rp) and all(
        p < len(hw) for p in hp
    ), "term position outside the token list"
    near = lambda ci, pos: any(ci < p <= ci + WINDOW for p in pos)
    rc = [i for i, w in enumerate(r) if w in CUES and near(ra[i], rp)]
    if not rc and not any(w in CUES for w in h):
        return out, ex
    r2h = {}
    h_from_cue = set()
    if r and h:
        for ch in jiwer.process_words(" ".join(r), " ".join(h)).alignments[0]:
            if ch.type in ("equal", "substitute"):
                for k in range(ch.ref_end_idx - ch.ref_start_idx):
                    r2h[ch.ref_start_idx + k] = ch.hyp_start_idx + k
    for i in rc:
        out["neg_ref"] += 1
        j = r2h.get(i)
        if j is not None and (h[j] == r[i] or h[j] in CUES):
            out["neg_kept"] += 1
        else:
            out["neg_dropped"] += 1
            ex.append(
                (
                    "dropped",
                    " ".join(r[max(0, i - 3) : i + WINDOW + 2]),
                    " ".join(
                        h[
                            max(0, (j if j is not None else min(i, len(h))) - 3) : (
                                j if j is not None else min(i, len(h))
                            )
                            + WINDOW
                            + 2
                        ]
                    ),
                )
            )
    for i, j in r2h.items():
        if r[i] in CUES:
            h_from_cue.add(j)
    for j, w in enumerate(h):
        if w in CUES and j not in h_from_cue and near(ha[j], hp):
            out["neg_added"] += 1
            ex.append(("added", "", " ".join(h[max(0, j - 3) : j + WINDOW + 2])))
    return out, ex
