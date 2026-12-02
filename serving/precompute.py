"""
Pre-compute this week's answers to a few fixed questions, for answers.json.

The portfolio's /api/ask serves these for free all week, and offers them as
suggestions whenever a live answer is not available (PLAN.md Phase 6). They
come from the same agent and the same serving.duckdb a live answer would, so a
pre-computed answer and a live one to the same question agree.

This stage never fails the run, like the Sleeper snapshot. Nothing in the run
depends on it, and the edge treats a missing answers.json as "no free answers
this week", so a Gemini outage costs a week of suggestions rather than a week
of stats. It is also why every failure here is printed rather than raised.

The model calls come out of the free Gemini key's ~20 a day. The Job runs
Tuesdays at 05:00 Pacific, inside the same quota day as Tuesday's live
questions, so this list is kept short. Each question costs two to three calls.
"""
from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Callable

ANSWERS_SCHEMA_VERSION = 1

# The portfolio edge's maxAnswerBytes (server/answers.go). It rejects the
# WHOLE answers.json if any one response is larger, so an oversized answer is
# dropped here instead of costing the week every suggestion.
MAX_ANSWER_BYTES = 64 * 1024

# publish.py writes answers.json with json.dumps(indent=2), and the edge
# measures each response as the bytes it occupies in that file. A response
# sits three levels deep (document, answers list, entry), so every line after
# its first carries this many more spaces than a standalone indent=2 dump.
_NESTED_INDENT = 3 * 2

# One per tool path the agent has, so the suggestions show what it can do.
#
# They name their weeks. The first list said "next week" and "last week",
# and on 2026-12-01 the agent refused both and published the refusals. The
# agent is now told the weeks (agent.respond.week_context), but a question a
# visitor clicks should not depend on that, and "week 13" also tells them
# exactly what they are about to read.
def questions(season: int, completed_week: int, upcoming_week: int) -> list[str]:
    return [
        f"Who are the top 10 quarterbacks by model CPOE in the {season} season?",
        f"Who are the top 10 projected half-PPR running backs for week {upcoming_week}?",
        f"Who are the top 10 projected half-PPR wide receivers for week {upcoming_week}?",
        f"Which tight ends scored the most PPR points in week {completed_week}?",
    ]


def _has_evidence(response: dict) -> bool:
    """
    True when the answer rests on at least one row a tool returned.

    The gate that keeps a non-answer out of answers.json. A refusal ("I cannot
    determine next week") is a well-formed response with an answer string, so
    checking for an answer let two of them through on 2026-12-01. Every one of
    the questions above is answered from rows, so no rows means no answer.
    """
    return any(e.get("rows") for e in response.get("evidence") or [])


def _published_size(response: dict) -> int:
    """Bytes the response will occupy inside answers.json, as the edge counts them."""
    text = json.dumps(response, indent=2)
    return len(text.encode()) + _NESTED_INDENT * text.count("\n")


def _is_quota_error(exc: Exception) -> bool:
    """Same test backend/main.py uses to map an agent failure to a 429."""
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    msg = str(exc).lower()
    return code == 429 or "429" in msg or "quota" in msg or "resource_exhausted" in msg


def _default_ask(serving_db: Path) -> Callable[[str], dict] | None:
    """The real agent, pointed at this run's serving.duckdb, or None if it cannot run."""
    if not os.environ.get("GOOGLE_API_KEY"):
        print("  no GOOGLE_API_KEY: not pre-computing answers")
        return None
    # Imported here so a pipeline run without the agent's dependencies, or
    # without a key, still publishes. The agent reads tools._DB_PATH at call
    # time, the same hook ci/check_agent_tools.py uses.
    import agent.tools as tools
    from agent.respond import ask_async

    tools._DB_PATH = serving_db

    def ask(question: str) -> dict:
        return asyncio.run(ask_async(question)).model_dump(mode="json")

    return ask


def build_answers(
    season: int,
    completed_week: int,
    upcoming_week: int,
    serving_db: Path,
    ask: Callable[[str], dict] | None = None,
) -> dict | None:
    """
    Answer this run's questions and return the answers.json document, or None.

    None means nothing to publish: no key, or every question failed. A partial
    set is published, since each answer stands on its own. A quota error stops
    the loop early, because every later question would hit the same wall.
    """
    if ask is None:
        ask = _default_ask(serving_db)
        if ask is None:
            return None

    answers = []
    for question in questions(season, completed_week, upcoming_week):
        try:
            response = ask(question)
        except Exception as exc:  # noqa: BLE001 - this stage never fails the run
            print(f"  pre-compute failed for {question!r}: {type(exc).__name__}: {exc}")
            if _is_quota_error(exc):
                print("  Gemini quota reached, stopping pre-compute early")
                break
            continue
        if not isinstance(response, dict) or not response.get("answer"):
            print(f"  pre-compute returned no answer for {question!r}, skipping")
            continue
        if not _has_evidence(response):
            print(f"  pre-compute answer for {question!r} has no evidence rows, skipping: "
                  f"{str(response.get('answer'))[:120]!r}")
            continue
        size = _published_size(response)
        if size > MAX_ANSWER_BYTES:
            print(f"  pre-compute answer for {question!r} is {size} bytes, over the edge's "
                  f"{MAX_ANSWER_BYTES}, skipping")
            continue
        answers.append({"question": question, "response": response})

    if not answers:
        return None
    return {
        "schema_version": ANSWERS_SCHEMA_VERSION,
        "season": season,
        "completed_week": completed_week,
        "answers": answers,
    }
