"""
Scoring for the agent eval, PLAN.md Phase 5 item 1.

  tool      a correct answer calls the expected tool with the expected arguments
  facts     every truth value appears in the answer
  grounded  every number the answer states appears in that answer's evidence
  abstain   for a refusal case, grounded is the whole check

grounded checks the prompt's own first rule, "state only numbers you
retrieved with a tool in THIS answer". It catches an invented number. It does
not catch a refusal that is wrong but cites real numbers, a correct number
reached by the wrong route, or an invented small integer, since those are
exempt below. The facts check covers the last one wherever a case has truth.
"""
from __future__ import annotations

import numbers
import re
from dataclasses import dataclass
from typing import Any

# Integers this small are ranks, counts and week numbers ("top 5", "week 12"),
# and requiring evidence for them would fail answers for restating the question.
SMALL_INT = 25
SEASONS = range(1999, 2031)

# gsis ids look like 00-0036442 and would otherwise parse as two numbers.
_GSIS = re.compile(r"\b\d{2}-\d{7}\b")
# A leading minus counts only when it is not a hyphen inside a word or range,
# so "6.18-30.63" reads as 6.18 and 30.63, not 6.18 and -30.63.
_NUMBER = re.compile(r"(?<![\w.])-?\d[\d,]*(?:\.\d+)?%?")
_INITIAL = re.compile(r"^([A-Z])\.\s*(\S+)$")
_SUFFIX = re.compile(r"\s+(?:Jr\.?|Sr\.?|II|III|IV)$")


@dataclass(frozen=True)
class Stated:
    """A number as the answer wrote it."""

    raw: str          # "47%", "1,228", "21.45"
    value: float      # 47.0, 1228.0, 21.45
    decimals: int     # digits after the point as written: 0, 0, 2
    is_percent: bool  # True for "47%"


def stated_numbers(text: str) -> list[Stated]:
    out = []
    for m in _NUMBER.finditer(_GSIS.sub(" ", text)):
        raw = m.group(0).rstrip(",")
        body = raw.rstrip("%").replace(",", "")
        decimals = len(body.split(".")[1]) if "." in body else 0
        out.append(Stated(raw, float(body), decimals, raw.endswith("%")))
    return out


def number_matches(stated: Stated, value: float) -> bool:
    """
    Does a number the answer wrote correspond to a value from evidence?

    Both the grounding check and the facts check call this, so it decides
    what the eval's headline number means.
    """
    # Half a unit in the last place the answer wrote, so "21.5" covers 21.45
    # to 21.55 and "21" covers 20.5 to 21.5. A tolerance rather than round(),
    # because round(21.45, 1) is 21.4 in binary floating point and would fail
    # a correct answer. The 1e-9 is for the same reason: 21.5 - 21.45 comes
    # out a hair over 0.05.
    tolerance = 0.5 * 10 ** -stated.decimals + 1e-9
    # Percent columns are stored on both scales, completion_pct as 72.0 and
    # target_share as 0.4667, so a "%" could mean either.
    candidates = (value, value * 100) if stated.is_percent else (value,)
    # Magnitude only. "8.4 below expectation" for a model_cpoe of -8.4 is a
    # grounded number whose sign the prose carries. A wrong sign is a
    # correctness problem for the facts check, not a provenance problem.
    return any(abs(abs(stated.value) - abs(c)) <= tolerance for c in candidates)


def _exempt(stated: Stated, question: str) -> bool:
    if stated.decimals == 0 and not stated.is_percent:
        if 0 <= stated.value <= SMALL_INT or stated.value in SEASONS:
            return True
    return any(q.value == stated.value for q in stated_numbers(question))


def _evidence_values(evidence: list[Any]) -> list[float]:
    # numbers.Real covers the numpy scalars pandas can leave behind, which
    # isinstance(v, (int, float)) would miss for int64. bool is excluded
    # because it is an int subclass and True would ground every 1.
    return [
        float(v)
        for ev in evidence
        for row in ev.rows
        for v in row.values()
        if isinstance(v, numbers.Real) and not isinstance(v, bool)
    ]


def ungrounded(answer: str, question: str, evidence: list[Any]) -> list[str]:
    values = _evidence_values(evidence)
    return [
        s.raw
        for s in stated_numbers(answer)
        if not _exempt(s, question) and not any(number_matches(s, v) for v in values)
    ]


def name_present(answer: str, name: str) -> bool:
    """
    Whether a player or phrase appears in the answer.

    The pbp marts abbreviate ("D.Maye") and mart_player_week does not
    ("DeVonta Smith"), so an initial form accepts either "D.Maye" or
    "Drake Maye". A full name must not be followed by a hyphen, because
    DeVonta Smith and Jaxon Smith-Njigba were WR1 and WR2 in 2026 week 12,
    and a plain substring match would credit the wrong one.
    """
    name = _SUFFIX.sub("", name.strip())
    m = _INITIAL.match(name)
    if m:
        # Case sensitive, so the initial D does not match "did Maye".
        pattern = rf"\b{m.group(1)}[\w'.]*\s*{re.escape(m.group(2))}\b(?!-)"
        return re.search(pattern, answer) is not None
    return re.search(rf"\b{re.escape(name)}\b(?!-)", answer, re.IGNORECASE) is not None


def missing_facts(answer: str, facts: list[Any]) -> list[str]:
    stated = stated_numbers(answer)
    missing = []
    for fact in facts:
        if isinstance(fact, numbers.Real) and not isinstance(fact, bool):
            if not any(number_matches(s, float(fact)) for s in stated):
                missing.append(str(fact))
        elif not name_present(answer, str(fact)):
            missing.append(str(fact))
    return missing


def _arg_equal(got: Any, want: Any) -> bool:
    if isinstance(want, str) and isinstance(got, str):
        return got.strip().lower() == want.strip().lower()
    try:
        return float(got) == float(want)
    except (TypeError, ValueError):
        return got == want


def tool_matches(tool_calls: list[Any], tool: str | None, args: dict[str, Any]) -> bool:
    if tool is None:
        return True
    return any(
        call.tool == tool and all(_arg_equal(call.inputs.get(k), v) for k, v in args.items())
        for call in tool_calls
    )


def score(kind: str, tool: str | None, args: dict, facts: list[Any], question: str, response: Any) -> dict:
    bad = ungrounded(response.answer, question, response.evidence)
    result: dict[str, Any] = {"grounded": not bad, "ungrounded": bad}
    if kind == "abstain":
        result["passed"] = not bad
        return result
    missing = missing_facts(response.answer, facts)
    tool_ok = tool_matches(response.tool_calls, tool, args)
    result.update(tool=tool_ok, facts=not missing, missing=missing)
    result["passed"] = tool_ok and not missing and not bad
    return result
