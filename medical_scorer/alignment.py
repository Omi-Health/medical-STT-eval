import bisect
from difflib import SequenceMatcher

WINDOW = 32


def projection(ref_words, hyp_words, excluded=()):
    """Locate mentions using surrounding non-entity words, not the entity itself.

    Matched anchors define local coordinates. No nearby anchor means no
    unlimited search for a matching clinical word somewhere in the transcript.
    """
    a = [(i, w) for i, w in enumerate(ref_words) if w not in excluded]
    b = [(i, w) for i, w in enumerate(hyp_words) if w not in excluded]
    sm = SequenceMatcher(None, [w for _, w in a], [w for _, w in b], autojunk=False)
    anchors = []
    for block in sm.get_matching_blocks():
        anchors.extend(
            (a[block.a + k][0], b[block.b + k][0]) for k in range(block.size)
        )
    positions = [i for i, _ in anchors]

    def expected(i):
        at = bisect.bisect_left(positions, i)
        before = anchors[at - 1] if at else None
        after = anchors[at] if at < len(anchors) else None
        if before and after:
            return before[1] + (i - before[0]) * (after[1] - before[1]) / (
                after[0] - before[0]
            )
        near = before or after
        return i + near[1] - near[0] if near else i

    return expected


def align(ref, hyp, expected):
    """Order-preserving entity alignment with a hard local-context bound."""
    n, m = len(ref), len(hyp)
    dp = [[0.0] * (m + 1) for _ in range(n + 1)]
    back = {}
    for i in range(1, n + 1):
        dp[i][0] = i
        back[i, 0] = "missing"
    for j in range(1, m + 1):
        dp[0][j] = j
        back[0, j] = "extra"
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            distance = abs(expected(ref[i - 1]["position"]) - hyp[j - 1]["position"])
            same = ref[i - 1]["key"] == hyp[j - 1]["key"]
            pair = (
                (0 if same else 1) + min(distance, WINDOW) / 1000
                if distance <= WINDOW
                else float("inf")
            )
            choices = [
                (dp[i - 1][j - 1] + pair, "correct" if same else "wrong"),
                (dp[i - 1][j] + 1, "missing"),
                (dp[i][j - 1] + 1, "extra"),
            ]
            dp[i][j], back[i, j] = min(choices, key=lambda x: x[0])
    out = []
    i, j = n, m
    while i or j:
        op = back[i, j]
        a = ref[i - 1] if op != "extra" else None
        b = hyp[j - 1] if op != "missing" else None
        out.append({"type": op, "reference": a, "hypothesis": b})
        i -= op != "extra"
        j -= op != "missing"
    return list(reversed(out))


def counts(operations):
    c = {
        k: sum(o["type"] == k for o in operations)
        for k in ("correct", "wrong", "missing", "extra")
    }
    c["reference"] = c["correct"] + c["wrong"] + c["missing"]
    c["hypothesis"] = c["correct"] + c["wrong"] + c["extra"]
    c["errors"] = c["wrong"] + c["missing"] + c["extra"]
    c["reference_errors"] = c["wrong"] + c["missing"]
    c["error_rate"] = c["errors"] / c["reference"] if c["reference"] else None
    c["recall"] = c["correct"] / c["reference"] if c["reference"] else None
    c["precision"] = c["correct"] / c["hypothesis"] if c["hypothesis"] else None
    c["f1"] = (
        2 * c["correct"] / (c["reference"] + c["hypothesis"])
        if c["reference"] + c["hypothesis"]
        else None
    )
    return c
