"""When to stop the research loop, computed in code from the drafts alone (no model call).

`specifics(text)` is the set of numbers and proper names in a draft. A round's novelty is how many of
its specifics appeared in no earlier draft. The orchestrator uses should_stop() live, and
scripts/analyze.py replays the same function over recorded runs.
"""

import re

_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")
_NAME = re.compile(r"\b[A-Z][A-Za-z0-9'\u2019-]*[a-z0-9][A-Za-z0-9'\u2019-]*(?:\s+[A-Z][A-Za-z0-9'\u2019-]+)*")


def specifics(text: str) -> set[str]:
    """Numbers, and capitalized words that do not merely open a sentence, bullet or heading."""
    out = {n.replace(",", "") for n in _NUM.findall(text) if len(n.replace(",", "")) > 1}
    for line in text.splitlines():
        if line.lstrip().startswith("#"):
            continue
        line = re.sub(r"[*_`]", "", line)
        for m in _NAME.finditer(line):
            before = line[:m.start()].rstrip()
            if not before or before[-1] in ".!?:-\u2022\u2013\u2014(\"\u201c":
                continue
            out.add(m.group().lower())
    return out


def novelty(drafts: list[str]) -> list[tuple[int, int]]:
    """Per round: (specifics not in any earlier draft, specifics seen so far including this round)."""
    seen: set[str] = set()
    out = []
    for d in drafts:
        s = specifics(d)
        new = len(s - seen)
        seen |= s
        out.append((new, len(seen)))
    return out


def should_stop(drafts: list[str], min_gain: float) -> bool:
    """True once the latest round added less than min_gain of everything found so far.

    Needs two rounds: the first has nothing to compare with.
    """
    if len(drafts) < 2:
        return False
    new, total = novelty(drafts)[-1]
    return total == 0 or new / total < min_gain


def rounds_in_budget(budget_s: float, first_round_s: float, next_round_s: float, builder_s: float) -> int:
    """Most rounds that fit a time budget; at least 1, because the builder needs one draft."""
    left = budget_s - builder_s - first_round_s
    return 1 if left < 0 else 1 + int(left // next_round_s)
