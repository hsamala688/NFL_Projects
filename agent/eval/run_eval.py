"""
Run the agent eval, from the repo root:

    python -m agent.eval.run_eval --truth-only    # free: check every case's truth
    python -m agent.eval.run_eval                 # 3 runs per case, live API
    python -m agent.eval.run_eval --runs 1 --only qb_epa_leader_2023

The live mode needs GEMINI_API_KEY in the root .env and costs real calls,
which is why this runs by hand and not in CI. It runs the agent exactly as
configured, with no temperature override, because an eval at a temperature
production does not use measures a different agent. Three runs per case
measure the variance instead of hiding it.

Every answer is written to logs/eval/ (gitignored). A pass rate without the
answers behind it is a number nobody can check.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import subprocess
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import duckdb

from agent.eval import scoring
from agent.eval.cases import CASES, Case
from agent.respond import ask_with_usage
from agent.tools import _DB_PATH
from serving.publish import week_context

RESULTS_DIR = Path("logs/eval")
RETRY_WAITS = (15, 45, 90)


def _fill(value, ctx: dict):
    """Fill {season}/{completed}/{upcoming}, and keep numbers numeric."""
    if not isinstance(value, str):
        return value
    filled = value.format(**ctx)
    return int(filled) if filled.lstrip("-").isdigit() else filled


class DailyQuotaExhausted(Exception):
    """A per-day quota. No retry inside one run can wait it out."""


def _rate_limited(exc: Exception) -> bool:
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "quota" in msg


def _daily_quota(exc: Exception) -> bool:
    # The AI Studio free tier allows 20 requests per model per day. Its 429
    # names the quota GenerateRequestsPerDayPerProjectPerModel-FreeTier and
    # asks for a retry hours out, so backing off for seconds only burns time.
    msg = str(exc).lower()
    return "perday" in msg or "per day" in msg


async def _ask(question: str):
    for wait in (*RETRY_WAITS, None):
        try:
            return await ask_with_usage(question)
        except Exception as exc:
            if _daily_quota(exc):
                raise DailyQuotaExhausted(str(exc)[:300]) from exc
            if wait is None or not _rate_limited(exc):
                raise
            print(f"      rate limited, waiting {wait}s")
            await asyncio.sleep(wait)


async def _run_case(case: Case, question: str, args: dict, facts: list, runs: int) -> list[dict]:
    out = []
    for i in range(runs):
        try:
            response, usage = await _ask(question)
        except DailyQuotaExhausted:
            raise
        except Exception as exc:
            out.append({"run": i, "passed": False, "error": str(exc)[:500]})
            continue
        result = scoring.score(case.kind, case.tool, args, facts, question, response)
        result.update(
            run=i,
            usage=usage,
            answer=response.answer,
            confidence=response.confidence,
            tool_calls=[tc.model_dump() for tc in response.tool_calls],
        )
        out.append(result)
    return out


def _summarize(results: list[dict]) -> None:
    print()
    by_group: dict[str, list[bool]] = defaultdict(list)
    checks: dict[str, list[bool]] = defaultdict(list)
    usage = []
    for r in results:
        runs = r["runs"]
        passed = sum(x["passed"] for x in runs)
        failing = sorted({k for x in runs for k in ("tool", "facts", "grounded") if x.get(k) is False})
        errors = sum("error" in x for x in runs)
        note = ", ".join(failing) + (f", {errors} error" if errors else "")
        print(f"  {r['id']:<34} {passed}/{len(runs)}  {note}")
        for x in runs:
            by_group[r["group"]].append(x["passed"])
            if "usage" in x:
                usage.append(x["usage"])
            for k in ("tool", "facts", "grounded"):
                if k in x:
                    checks[k].append(x[k])
            if r["kind"] == "abstain" and "grounded" in x:
                checks["abstain"].append(x["grounded"])

    print("\n  by group")
    for group, vals in by_group.items():
        print(f"    {group:<20} {sum(vals)}/{len(vals)}  {sum(vals) / len(vals):.0%}")
    print("\n  by check")
    for k, vals in checks.items():
        print(f"    {k:<20} {sum(vals)}/{len(vals)}  {sum(vals) / len(vals):.0%}")
    if usage:
        print("\n  per question, mean")
        for k in ("model_calls", "prompt_tokens", "output_tokens"):
            print(f"    {k:<20} {statistics.mean(u[k] for u in usage):,.1f}")
    total = [x["passed"] for r in results for x in r["runs"]]
    print(f"\n  overall {sum(total)}/{len(total)}  {sum(total) / len(total):.0%}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--only", help="comma separated case ids")
    parser.add_argument("--truth-only", action="store_true", help="compute truth, make no API calls")
    args = parser.parse_args()

    wanted = set(args.only.split(",")) if args.only else None
    cases = [c for c in CASES if wanted is None or c.id in wanted]
    if wanted and len(cases) != len(wanted):
        parser.error(f"unknown case ids: {sorted(wanted - {c.id for c in cases})}")

    # Same config the agent's tools use. DuckDB refuses a second connection
    # to one file in one process under a different config.
    con = duckdb.connect(str(_DB_PATH), read_only=True, config={"enable_external_access": False})
    season, completed, upcoming = week_context(con)
    ctx = {"season": season, "completed": completed, "upcoming": upcoming}
    print(f"season {season}, completed week {completed}, upcoming week {upcoming}\n")

    prepared = []
    for case in cases:
        question = case.question.format(**ctx)
        case_args = {k: _fill(v, ctx) for k, v in case.args.items()}
        try:
            facts = case.truth(con, ctx) if case.truth else []
        except Exception as exc:
            print(f"  {case.id:<34} TRUTH FAILED: {exc}")
            continue
        if case.truth and not facts:
            print(f"  {case.id:<34} TRUTH EMPTY: the query found nothing, so the case would pass vacuously")
            continue
        print(f"  {case.id:<34} {facts}")
        prepared.append((case, question, case_args, facts))
    con.close()

    if args.truth_only:
        return 0

    from agent.agent import root_agent

    sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    # A result from uncommitted code says so, since its sha alone would point
    # at code that did not produce it.
    if subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip():
        sha += "-dirty"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / f"{stamp}-{sha}.json"
    meta = {
        "generated_at": stamp, "git_sha": sha, "model": root_agent.model,
        "runs_per_case": args.runs, "context": ctx,
    }

    async def run_all() -> list[dict]:
        results = []
        for case, question, case_args, facts in prepared:
            print(f"  asking {case.id}")
            try:
                runs = await _run_case(case, question, case_args, facts, args.runs)
            except DailyQuotaExhausted as exc:
                print(
                    f"\n  STOPPED at {case.id}: daily quota exhausted, "
                    f"{len(results)} of {len(prepared)} cases complete.\n  {exc}"
                )
                break
            results.append({
                "id": case.id, "group": case.group, "kind": case.kind,
                "question": question, "expected_tool": case.tool,
                "expected_args": case_args, "facts": [str(f) for f in facts], "runs": runs,
            })
            # After every case, so a quota stop or a kill keeps everything
            # already paid for.
            path.write_text(json.dumps({**meta, "cases": results}, indent=2, default=str))
        return results

    print()
    results = asyncio.run(run_all())
    if not results:
        print("\n  nothing scored")
        return 1
    _summarize(results)
    print(f"\n  wrote {path}")
    return 0 if len(results) == len(prepared) else 1


if __name__ == "__main__":
    raise SystemExit(main())
