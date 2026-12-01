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

    message = genai_types.Content(
        role="user",
        parts=[genai_types.Part(text=question)],
    )

    pending_calls: dict[str, tuple[str, dict]] = {}
    tool_calls: list[ToolCallRecord] = []
    evidence: list[EvidenceRow] = []
    raw_answer = ""
    # One usage_metadata per model call. Thought tokens are billed as output,
    # so they count toward output_tokens even though flash-lite rarely uses
    # them.
    usage = {"model_calls": 0, "prompt_tokens": 0, "output_tokens": 0}

    async for event in runner.run_async(
        user_id="cli",
        session_id=session.id,
        new_message=message,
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
                    raw_answer += part.text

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
