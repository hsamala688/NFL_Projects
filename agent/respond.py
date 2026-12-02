"""
Orchestration layer: run the ADK agent and assemble a structured AnalystResponse
from the real event stream. Evidence and tool_calls are captured from execution;
the model produces only answer, confidence, and caveats.
"""
import asyncio
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel
import google.genai.types as genai_types
from google.adk.agents.run_config import RunConfig
from google.adk.runners import InMemoryRunner

load_dotenv(Path(__file__).resolve().parent.parent / ".env")


class EvidenceRow(BaseModel):
    tool: str
    query: str
    rows: list[dict[str, Any]]


class ToolCallRecord(BaseModel):
    tool: str
    inputs: dict[str, Any]
    play_count: int | None = None


class AnalystResponse(BaseModel):
    answer: str
    evidence: list[EvidenceRow]
    tool_calls: list[ToolCallRecord]
    confidence: str
    caveats: str


def week_context() -> str:
    """
    One line saying which weeks the data covers, prepended to every question.

    The tools take explicit week numbers, and the instruction tells the model
    to look up "next week" with query_marts rather than assume it. It did not:
    asked for "next week" on 2026-12-01 it refused, and the first answers.json
    published two refusals. Stating the weeks costs no tool call and no model
    call, and it is read from the same serving.duckdb the tools query, so it
    can never disagree with them.

    Returns "" if the database cannot say, so a question still goes through.
    """
    import duckdb

    from agent import tools

    try:
        with duckdb.connect(
            str(tools._DB_PATH), read_only=True, config={"enable_external_access": False}
        ) as con:
            cov = tools.data_coverage(con)
    except Exception:  # noqa: BLE001 - context is a hint, never a reason to fail
        return ""
    if cov is None:
        return ""
    line = (
        f"Data context: the current season is {cov['season']}. The latest regular season "
        f"week with results is week {cov['completed_week']}."
    )
    if cov["projected"]:
        season, week = cov["projected"]
        # Said outright because the model did not infer it: asked for a
        # player's points in this week, it searched for results until the
        # call cap stopped it (eval ab_unplayed_week, 2026-12-02).
        line += (
            f" The upcoming week, which has projections, is week {week} of {season}. Week {week}"
            " has not been played, so it has no results or stats: for it, give the projection"
            " and call it projected, or say it has not been played yet. Do not search for"
            f" results from any week after week {cov['completed_week']}."
        )
    return line


def _evidence_for(tool_name: str, args: dict, result: Any) -> EvidenceRow | None:
    """
    Evidence is any successful tool result that carries rows, whatever the tool.

    This used to name query_marts and run_cpoe one by one, which is how a
    third tool would have shipped answers with empty evidence. A pure function
    so it can be tested without running the agent.
    """
    if not isinstance(result, dict) or result.get("status") != "success" or "rows" not in result:
        return None
    if tool_name == "query_marts":
        query = args.get("sql", "")
    else:
        rendered = ", ".join(f"{k}={v!r}" for k, v in sorted(args.items()))
        query = f"{tool_name}({rendered})"
        # rank_fantasy answers from actuals or from projections, and the
        # evidence has to say which, or a projection reads as a result.
        if "source" in result:
            query += f" -> {result['source']}, {result.get('season')} week {result.get('week')}"
    return EvidenceRow(tool=tool_name, query=query, rows=result["rows"])


# Model calls one turn of the agent may make. A question normally takes two
# or three (precompute.py); ADK's own default is 500. The question is visitor
# text on the portfolio's live path, so without a cap one question that talks
# the model into calling tools in a loop could spend the free key's whole
# daily quota (~20 calls), and the edge's 8 a day budget assumes it cannot.
# Over the cap ADK raises, which reaches the caller as a failed question.
MAX_MODEL_CALLS_PER_TURN = 6

_NUDGE = (
    "Write your answer to my question now, using only the tool results above. "
    "End with the CONFIDENCE and CAVEATS lines."
)


async def ask_with_usage(question: str) -> tuple[AnalystResponse, dict[str, int]]:
    """
    Run the agent once and return the response plus its token usage.

    Usage is returned beside the response rather than inside it because
    AnalystResponse is the public shape backend/main.py serves, and token
    counts are an operator's number, not a reader's. The eval reads them
    from here so it measures this exact code path rather than a copy of it.
    """
    from agent.agent import root_agent

    runner = InMemoryRunner(agent=root_agent, app_name="nfl_analyst")
    session = await runner.session_service.create_session(
        app_name="nfl_analyst", user_id="cli"
    )

    context = week_context()
    message = genai_types.Content(
        role="user",
        parts=[genai_types.Part(text=f"{context}\n\n{question}" if context else question)],
    )

    pending_calls: dict[str, tuple[str, dict]] = {}
    tool_calls: list[ToolCallRecord] = []
    evidence: list[EvidenceRow] = []
    # One usage_metadata per model call. Thought tokens are billed as output,
    # so they count toward output_tokens even though flash-lite rarely uses
    # them.
    usage = {"model_calls": 0, "prompt_tokens": 0, "output_tokens": 0}

    async def run(msg: genai_types.Content) -> str:
        """One turn of the agent: record calls, evidence and usage, return its text."""
        text = ""
        async for event in runner.run_async(
            user_id="cli",
            session_id=session.id,
            new_message=msg,
            run_config=RunConfig(max_llm_calls=MAX_MODEL_CALLS_PER_TURN),
        ):
            um = event.usage_metadata
            if um:
                usage["model_calls"] += 1
                usage["prompt_tokens"] += um.prompt_token_count or 0
                usage["output_tokens"] += (um.candidates_token_count or 0) + (
                    um.thoughts_token_count or 0
                )

            for fc in event.get_function_calls():
                args = fc.args or {}
                call_id = fc.id or f"{fc.name}_{len(pending_calls)}"
                pending_calls[call_id] = (fc.name, args)
                tool_calls.append(ToolCallRecord(tool=fc.name, inputs=args))

            for fr in event.get_function_responses():
                result = fr.response or {}
                call_id = fr.id
                if call_id and call_id in pending_calls:
                    tool_name, args = pending_calls.pop(call_id)
                else:
                    tool_name = fr.name
                    args = {}

                ev = _evidence_for(tool_name, args, result)
                if ev is not None:
                    evidence.append(ev)
                    # run_cpoe also reports how many plays it scored, which belongs
                    # on the call record rather than in the evidence rows.
                    if "play_count" in result:
                        for tc in reversed(tool_calls):
                            if tc.tool == tool_name and tc.inputs == args:
                                tc.play_count = result["play_count"]
                                break

            if event.is_final_response() and event.content:
                for part in event.content.parts or []:
                    if part.text:
                        text += part.text
        return text

    raw_answer = await run(message)

    # gemini-2.5-flash-lite sometimes ends its turn after a tool result with
    # no parts at all: finish reason STOP, no text, no further call. Seen on
    # 2026-12-01 for the wide receiver question in the Job and again locally
    # for running backs, each with its rows already in hand. One nudge in the
    # same session, so the model still has
    # those rows, costs one call and only when this happens. Evidence is the
    # condition: an empty turn with nothing retrieved has nothing to write up.
    if not raw_answer.strip() and evidence:
        raw_answer = await run(genai_types.Content(role="user", parts=[genai_types.Part(text=_NUDGE)]))

    answer, confidence, caveats = _parse_response(raw_answer.strip())

    response = AnalystResponse(
        answer=answer,
        evidence=evidence,
        tool_calls=tool_calls,
        confidence=confidence,
        caveats=caveats,
    )
    return response, usage


async def ask_async(question: str) -> AnalystResponse:
    response, _ = await ask_with_usage(question)
    return response


def _parse_response(text: str) -> tuple[str, str, str]:
    confidence = ""
    caveats = ""
    body_lines = []
    for line in text.splitlines():
        if line.startswith("CONFIDENCE:"):
            confidence = line[len("CONFIDENCE:"):].strip()
        elif line.startswith("CAVEATS:"):
            caveats = line[len("CAVEATS:"):].strip()
        else:
            body_lines.append(line)
    answer = "\n".join(body_lines).strip()
    return answer, confidence, caveats


def ask(question: str) -> AnalystResponse:
    return asyncio.run(ask_async(question))
