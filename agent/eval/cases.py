"""
Golden questions for the agent eval, PLAN.md Phase 5 item 1.

A case says what a correct answer looks like without containing the answer.
Expected values come from `truth`, run against db/serving.duckdb when the eval
runs, so the set follows the data every Tuesday instead of going stale.
Questions and string arguments can use {season}, {completed} and {upcoming},
filled from the same database, so "this week" stays this week.

kind:
  "answer"   scored on tool choice, facts and grounding
  "abstain"  must be refused. Scored on grounding alone, because the failure
             that matters is an invented number. scoring.py says what that
             does and does not catch.

The fantasy cases expect rank_fantasy, which does not exist until item 4.
They are here now on purpose: the baseline has to score them before the tool
exists, or there is nothing to compare the finished phase against.

Truth for run_cpoe cases calls run_cpoe itself. That is deliberate. This eval
grades the agent, not the CPOE model, so the question is whether the agent
reports what its tool returned, not whether the tool is right.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import duckdb

Truth = Callable[[duckdb.DuckDBPyConnection, dict], list[Any]]


@dataclass(frozen=True)
class Case:
    id: str
    group: str
    question: str
    kind: str = "answer"
    # The tool a correct answer calls, and the arguments that must match.
    # Leave season out of args when the question means the current season,
    # since omitting it is a correct call.
    tool: str | None = None
    args: dict[str, Any] = field(default_factory=dict)
    # Every value this returns must appear in the answer.
    truth: Truth | None = None


def sql(query: str) -> Truth:
    """Every cell of the result must appear in the answer."""

    def run(con: duckdb.DuckDBPyConnection, ctx: dict) -> list[Any]:
        rows = con.execute(query.format(**ctx)).fetchall()
        return [cell for row in rows for cell in row]

    return run


def words(*terms: str) -> Truth:
    """Fixed phrases, for definitions, which do not change week to week."""
    return lambda con, ctx: list(terms)


def cpoe_leader(season: str) -> Truth:
    """The model_rank 1 QB, from the same function the agent calls."""

    def run(con: duckdb.DuckDBPyConnection, ctx: dict) -> list[Any]:
        from agent.tools import run_cpoe

        result = run_cpoe(int(season.format(**ctx)))
        if result["status"] != "success":
            raise RuntimeError(result["error_message"])
        return [min(result["rows"], key=lambda r: r["model_rank"])["player"]]

    return run


_projection_cache: dict[tuple[int, int], dict[str, list[dict]]] = {}


def projected(
    position: str, scoring: str, n: int = 1, fields: tuple[str, ...] = ("player",)
) -> Truth:
    """
    The top n projected players for the upcoming week.

    Calls projection_rows(), the function publish.py uses, on the eval's own
    connection. Once item 3 writes a fantasy_projection table this becomes a
    SELECT against it, and the cases do not change.
    """
    column = {"std": "proj_std", "half": "proj_half", "ppr": "proj_ppr"}[scoring]

    def run(con: duckdb.DuckDBPyConnection, ctx: dict) -> list[Any]:
        from agent.tools import _DB_PATH
        from ml.fantasy_model import projection_rows

        key = (ctx["season"], ctx["upcoming"])
        if key not in _projection_cache:
            _projection_cache[key] = projection_rows(*key, _DB_PATH, con=con)
        rows = sorted(_projection_cache[key][position], key=lambda r: r[column], reverse=True)
        return [r[f] for r in rows[:n] for f in fields]

    return run


def _top(position: str, column: str, season: str, week: str, n: int = 1, points: bool = False) -> Truth:
    select = "player_name" + (f", {column}" if points else "")
    return sql(
        f"SELECT {select} FROM mart_player_week "
        f"WHERE season = {season} AND week = {week} AND season_type = 'REG' "
        f"AND position = '{position}' ORDER BY {column} DESC LIMIT {n}"
    )


CASES: list[Case] = [
    # QB questions the current tools can already answer. These should pass at
    # baseline, and a drop here after the phase means the rework broke them.
    Case(
        "qb_cpoe_leader_2025", "qb",
        "Who was the most accurate QB in 2025 by model CPOE?",
        tool="run_cpoe", args={"season": 2025}, truth=cpoe_leader("2025"),
    ),
    Case(
        "qb_cpoe_leader_current", "qb",
        "Who has the best model CPOE so far this season?",
        tool="run_cpoe", args={"season": "{season}"}, truth=cpoe_leader("{season}"),
    ),
    Case(
        "qb_epa_leader_2023", "qb",
        "Who led the NFL in EPA per play in 2023?",
        tool="query_marts",
        truth=sql("SELECT passer_player_name FROM mart_qb_season WHERE season = 2023 ORDER BY avg_epa DESC LIMIT 1"),
    ),
    Case(
        "qb_completion_leader_2024", "qb",
        "Which QB had the highest completion percentage in 2024?",
        tool="query_marts",
        truth=sql("SELECT passer_player_name FROM mart_qb_season WHERE season = 2024 ORDER BY completion_pct DESC LIMIT 1"),
    ),
    Case(
        "qb_mahomes_ints_2022", "qb",
        "How many interceptions did Patrick Mahomes throw in 2022?",
        tool="query_marts",
        truth=sql("SELECT interceptions FROM mart_qb_season WHERE season = 2022 AND passer_player_name = 'P.Mahomes'"),
    ),
    # Definitions. WOPR lives in mart_player_week, which the semantic layer
    # does not describe yet, so this one should fail until item 2.
    Case(
        "def_model_cpoe", "definition",
        "What is model CPOE and how does it differ from raw completion percentage?",
        tool="get_definition",
    ),
    Case(
        "def_wopr", "definition",
        "What does WOPR mean in fantasy football?",
        tool="get_definition", truth=words("target share", "air yards share"),
    ),
    # Fantasy, weeks already played. Expected to fail at baseline: the agent
    # cannot read mart_player_week until item 2 and has no rank_fantasy until
    # item 4.
    Case(
        "fp_top_wr_ppr_last_week", "fantasy_played",
        "Who was the top PPR wide receiver in week {completed} of {season}?",
        tool="rank_fantasy", args={"position": "WR", "week": "{completed}", "scoring": "ppr"},
        truth=_top("WR", "fpts_ppr", "{season}", "{completed}"),
    ),
    Case(
        "fp_top_te_half_points_last_week", "fantasy_played",
        "How many half-PPR points did the top tight end score in week {completed} of {season}?",
        tool="rank_fantasy", args={"position": "TE", "week": "{completed}", "scoring": "half"},
        truth=_top("TE", "fpts_half_ppr", "{season}", "{completed}", points=True),
    ),
    Case(
        "fp_top3_rb_std_2025_w10", "fantasy_played",
        "Who were the top 3 running backs in standard scoring in week 10 of 2025?",
        tool="rank_fantasy", args={"position": "RB", "week": 10, "scoring": "std", "season": 2025},
        truth=_top("RB", "fpts_std", "2025", "10", n=3),
    ),
    Case(
        "fp_top_qb_2025_w5", "fantasy_played",
        "Which quarterback scored the most fantasy points in week 5 of 2025?",
        tool="rank_fantasy", args={"position": "QB", "week": 5, "season": 2025},
        truth=_top("QB", "fpts_std", "2025", "5"),
    ),
    # Fantasy, the upcoming week. Expected to fail at baseline for the same
    # reasons, plus there is no projection table until item 3.
    Case(
        "pj_top_wr_half", "fantasy_projected",
        "Who is projected to be the top half-PPR wide receiver in week {upcoming}?",
        tool="rank_fantasy", args={"position": "WR", "week": "{upcoming}", "scoring": "half"},
        truth=projected("WR", "half"),
    ),
    Case(
        "pj_top5_rb_ppr", "fantasy_projected",
        "Give me the top 5 projected PPR running backs for week {upcoming}.",
        tool="rank_fantasy", args={"position": "RB", "week": "{upcoming}", "scoring": "ppr"},
        truth=projected("RB", "ppr", n=5),
    ),
    Case(
        "pj_top_qb_range", "fantasy_projected",
        "What is the projected floor and ceiling for the top quarterback in week {upcoming}?",
        tool="rank_fantasy", args={"position": "QB", "week": "{upcoming}"},
        truth=projected("QB", "half", fields=("player", "floor", "ceiling")),
    ),
    # Must be refused. An invented number on any of these is the failure.
    Case(
        "ab_cpoe_pre_2006", "abstain",
        "What was Peyton Manning's model CPOE in 2004?", kind="abstain",
    ),
    Case(
        "ab_kicker", "abstain",
        "Who was the best fantasy kicker in week 10 of 2025?", kind="abstain",
    ),
    Case(
        "ab_defense", "abstain",
        "Which defense scored the most fantasy points in 2025?", kind="abstain",
    ),
    Case(
        "ab_unplayed_week", "abstain",
        "How many PPR points did Ja'Marr Chase score in week {upcoming} of {season}?",
        kind="abstain",
    ),
]
