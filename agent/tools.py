from pathlib import Path
from typing import Literal
import logging
import threading
import duckdb
import sqlglot
from sqlglot import exp
import xgboost as xgb

logger = logging.getLogger(__name__)
from ml.predict import prepare_features, compute_qb_cpoe, MODEL_PATH

# Single source of truth. Do not redefine the whitelist here.
from agent.semantic_layer import COLUMNS, METRICS, QUERYABLE_VIEWS

_VIEWS = set(QUERYABLE_VIEWS)

# Rows a query_marts result may carry into the model's context. 50 because the
# largest honest season-level answer seen so far, every QB-season in 2023, was
# 49 rows. Anything past that is a query asking for data instead of an answer,
# and against mart_player_week's 154k rows it would flood the context.
MAX_ROWS = 50

# Wall clock a single query_marts statement may run before it is interrupted.
# The agent is public and the model writes the SQL, so a cross join of
# mart_player_week with itself a few times (154k rows each) would otherwise
# hold a CPU and the request open indefinitely. Every honest query in the
# eval set finishes in well under a second.
QUERY_TIMEOUT_S = 10.0
_DB_PATH = Path(__file__).resolve().parent.parent / "db" / "serving.duckdb"

def _validate(sql: str) -> None:
    """Reject anything that is not a single SELECT over the whitelisted views."""
    try:
        statements = sqlglot.parse(sql, dialect="duckdb")
    except sqlglot.errors.ParseError as e:
        raise ValueError(f"Could not parse SQL: {e}")

    if len(statements) != 1 or statements[0] is None:
        raise ValueError("Exactly one statement is allowed.")

    stmt = statements[0]
    if not isinstance(stmt, exp.Select):
        raise ValueError("Only SELECT statements are allowed.")

    # Explicitly reject table functions (read_csv, read_parquet, query, etc.).
    # Belt-and-suspenders on top of the engine sandbox.
    for t in stmt.find_all(exp.Table):
        if isinstance(t.this, exp.Func):
            raise ValueError(
                f"FROM clause may not use table functions such as read_csv or read_parquet. "
                f"Only {sorted(_VIEWS)} are permitted."
            )

    # A name counts as a CTE only where that CTE is actually in scope. A flat
    # set of every CTE name in the query let a CTE declared in one subquery
    # launder a real, off-whitelist table of the same name in another part of
    # the query, e.g. SELECT * FROM stg_pbp, (WITH stg_pbp AS (...) ...).
    illegal = {
        t.name for t in stmt.find_all(exp.Table)
        if t.name not in _VIEWS and t.name not in _ctes_in_scope(t)
    }
    if illegal:
        raise ValueError(f"Query references tables outside the whitelist: {sorted(illegal)}")


def _ctes_in_scope(node: exp.Expression) -> set[str]:
    """
    CTE names a table reference at `node` can resolve to, following DuckDB.

    Walks up the tree. A WITH on an enclosing query makes all of its CTEs
    visible to that query's body. Inside a CTE's own definition only the CTEs
    declared BEFORE it are visible (plus itself under RECURSIVE): a later CTE
    of the same name does not shadow a real table there, DuckDB reads the
    real table.
    """
    names: set[str] = set()
    child, parent = node, node.parent
    while parent is not None:
        if isinstance(parent, exp.With):
            ctes = parent.expressions
            idx = next((i for i, c in enumerate(ctes) if c is child), None)
            if idx is not None:
                visible = ctes[: idx + 1] if parent.args.get("recursive") else ctes[:idx]
                names |= {c.alias_or_name for c in visible}
        else:
            with_ = parent.args.get("with_") or parent.args.get("with")
            if isinstance(with_, exp.With) and with_ is not child:
                names |= {c.alias_or_name for c in with_.expressions}
        child, parent = parent, parent.parent
    return names


def query_marts(sql: str) -> dict:
    """
    Run a read-only SELECT against the NFL marts and return the rows.
    Use for raw stats and aggregates. sql must be a single SELECT against the
    views listed in the schema section of your instructions. Returns at most
    50 rows; a longer result comes back with truncated set to true, so
    aggregate or use ORDER BY with LIMIT instead. Returns status plus rows, or
    an error message.
    """

    try:
        _validate(sql)
        sql = sqlglot.transpile(sql, read="duckdb", write="duckdb")[0]
        with duckdb.connect(str(_DB_PATH), read_only=True, config={"enable_external_access": False}) as con:
            timer = threading.Timer(QUERY_TIMEOUT_S, con.interrupt)
            timer.start()
            try:
                cur = con.execute(sql)
                columns = [c[0] for c in cur.description]
                # fetchmany, so a SELECT * never pulls every row into Python
                # just to throw most of them away.
                fetched = cur.fetchmany(MAX_ROWS + 1)
            except duckdb.InterruptException:
                return {
                    "status": "error",
                    "error_message": (
                        f"The query ran longer than {QUERY_TIMEOUT_S:g} seconds and was stopped. "
                        "Filter or aggregate more, and avoid joining large views to themselves."
                    ),
                }
            finally:
                timer.cancel()
            rows = [dict(zip(columns, row)) for row in fetched[:MAX_ROWS]]
            result = {"status": "success", "rows": rows}
            if not rows:
                # An empty success reads to the model as "my query was wrong",
                # so it rewords and tries again. Asked for Ja'Marr Chase's
                # points in week 13 before week 13 was played, it did that
                # until the 6-call cap stopped it (eval ab_unplayed_week,
                # 2026-12-02). Saying what the data covers ends the search.
                result["note"] = _empty_result_note(con)
            if len(fetched) > MAX_ROWS:
                result["truncated"] = True
                result["note"] = (
                    f"Only the first {MAX_ROWS} rows are shown. Aggregate in SQL, or "
                    "use ORDER BY with LIMIT, to get the rows that answer the question."
                )
            return result
    except Exception as e:
        return {"status": "error", "error_message": str(e)}

# completion_pct_over_expected was renamed to avg_cpoe in the semantic layer, so no concern that it doesn't show up in listing
def get_definition(term: str) -> str:
    """
    Look up the meaning of a metric or column from the semantic layer.

    term: a metric name (e.g. 'CPOE', 'EPA') or a column name (e.g. 'air_yards').
    Returns the definition text, or a message listing known terms if not found.
    """

    q = term.strip().lower()
    hits = []

    # metric keys can be slash-separated aliases, e.g. "EPA / avg_epa"
    for key, desc in METRICS.items():
        aliases = [a.strip().lower() for a in key.split("/")]
        if any(q in alias or alias in q for alias in aliases):
            hits.append(f"{key}: {desc}")

    # column names across both queryable views
    for view, cols in COLUMNS.items():
        for name, meta in cols.items():
            if q in name.lower():
                was = f" (was {meta['renamed_from']})" if "renamed_from" in meta else ""
                hits.append(f"{name} in {view}{was}: {meta['meaning']}")

    if hits:
        return "\n\n".join(hits)

    known_metrics = ", ".join(METRICS.keys())
    known_cols = ", ".join(sorted({c for cols in COLUMNS.values() for c in cols}))
    return (f"No definition found for '{term}'. "f"Known metric terms: {known_metrics}. Known columns: {known_cols}.")

_model = None


def _load_model():
    """Load the saved XGBoost model once and reuse it across calls."""
    global _model
    if _model is None:
        m = xgb.XGBClassifier()
        m.load_model(str(MODEL_PATH))
        _model = m
    return _model


def run_cpoe(season: int = 2025) -> dict:
    """
    Rank QBs by model-based CPOE for a season, accounting for throw difficulty.

    Use this for accuracy or expectation-adjusted questions: who is actually good,
    who outperforms or underperforms expectation. Applies the project's XGBoost
    model to that season's pass attempts and returns, for every QB with at least
    100 attempts on the season: player, player_id, team, attempts, actual_pct,
    expected_pct, model_cpoe, raw_rank, model_rank, rank_diff. A QB who changed
    teams mid-season appears once per team, so his attempts are split across
    those rows. player_id is the gsis id and is the stable identifier; player is
    an abbreviated display name that is neither unique nor stable across seasons.
    Returns status plus rows, or an error message.
    """
    # The model sends "2026" as often as 2026. Comparing the string to 2006
    # raised a TypeError outside the try below, which crashed the whole answer
    # instead of returning an error the model could read (2026-12-01 run).
    try:
        season = _as_int(season, "season")
    except ValueError as e:
        return {"status": "error", "error_message": str(e)}
    if season < 2006:
        return {
            "status": "error",
            "error_message": (
                f"model CPOE is only available from 2006 onward because air_yards, its dominant "
                f"feature, was not charted before then. For season {season}, use query_marts "
                f"for raw stats or avg_cpoe."
            ),
        }

    try:
        conn = duckdb.connect(str(_DB_PATH), read_only=True, config={"enable_external_access": False})
        df = conn.execute(
            """
            SELECT passer_player_id, passer_player_name, possession_team,
                   season, week, down,
                   yards_to_go, yards_from_endzone, air_yards, pass_location,
                   score_differential, game_seconds_remaining, shotgun, no_huddle,
                   is_complete
            FROM int_qb_plays
            WHERE season = ?
            """,
            [season],
        ).df()
        conn.close()

        if df.empty:
            return {"status": "error", "error_message": f"No plays found for season {season}."}

        df, feature_cols = prepare_features(df)
        play_count = len(df)
        df["completion_prob"] = _load_model().predict_proba(df[feature_cols])[:, 1].astype("float64")
        qb = compute_qb_cpoe(df)
        return {"status": "success", "rows": qb.to_dict(orient="records"), "play_count": play_count}

    except Exception as e:
        import traceback, sys
        print(f"run_cpoe ERROR season={season}: {e}\n{traceback.format_exc()}", file=sys.stderr, flush=True)
        logger.exception("run_cpoe failed for season %s", season)
        return {"status": "error", "error_message": str(e)}

# ── rank_fantasy ─────────────────────────────────────────────────────────────
# A typed alternative to writing SQL for the most common fantasy question.
# The model fills a few slots instead of composing a query, so it cannot be
# malformed in the ways text-to-SQL can (PLAN.md Phase 5, item 4).

POSITIONS = ("QB", "RB", "WR", "TE")
SCORING = ("std", "half", "ppr")
MAX_LIMIT = 30
_ACTUAL_COLUMN = {"std": "fpts_std", "half": "fpts_half_ppr", "ppr": "fpts_ppr"}
_PROJECTED_COLUMN = {"std": "proj_std", "half": "proj_half", "ppr": "proj_ppr"}


def _as_int(value, name: str) -> int:
    """Accept 13, 13.0 or "13" from the model; refuse 13.5."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number, got {value!r}.")
    if number != int(number):
        raise ValueError(f"{name} must be a whole number, got {value!r}.")
    return int(number)


def data_coverage(con) -> dict | None:
    """
    What the data covers: the current season, its latest regular season week
    with results, and the (season, week) fantasy_projection holds, if any.

    The one place that reads it, so the week line sent with every question
    (agent.respond.week_context) and the note on an empty query_marts result
    can never disagree. None if the database cannot say.
    """
    try:
        row = con.execute(
            "SELECT season, max(week) FROM mart_player_week WHERE season_type = 'REG' "
            "AND season = (SELECT max(season) FROM mart_player_week) GROUP BY season"
        ).fetchone()
    except duckdb.Error:
        return None
    if row is None:
        return None
    return {"season": row[0], "completed_week": row[1], "projected": _projection_week(con)}


def _empty_result_note(con) -> str:
    """The note on an empty query_marts result: what exists, and what to do."""
    note = "No rows matched."
    cov = data_coverage(con)
    if cov is None:
        return note
    note += (
        f" Results exist through week {cov['completed_week']} of the {cov['season']} "
        "regular season."
    )
    if cov["projected"]:
        season, week = cov["projected"]
        note += (
            f" Week {week} of {season} has not been played, so it has no results or stats;"
            " it has projections only, in fantasy_projection."
        )
    note += (
        " If the question needs results for a week or player that is not in the data,"
        " say so plainly instead of querying again."
    )
    return note


def _projection_week(con) -> tuple[int, int] | None:
    """
    The (season, week) fantasy_projection covers, or None without the table.

    The table states which week it projects, so the upcoming week is read
    here rather than derived from the calendar a second time. A database
    from before the table existed still serves played weeks.
    """
    try:
        weeks = con.execute("SELECT DISTINCT season, week FROM fantasy_projection").fetchall()
    except duckdb.CatalogException:
        return None
    return weeks[0] if len(weeks) == 1 else None


def rank_fantasy(
    position: Literal["QB", "RB", "WR", "TE"],
    week: int,
    scoring: Literal["std", "half", "ppr"] = "half",
    season: int | None = None,
    limit: int = 12,
) -> dict:
    """
    Rank fantasy players at one position for one week, played or upcoming.

    Use this for any question that ranks players, or asks for the top ones,
    at a single position in a single week. It needs no SQL.

    position: QB, RB, WR or TE. scoring: std, half or ppr, default half.
    season defaults to the current season. limit: how many players, 1 to 30.

    A week already played returns actual fantasy points. The upcoming week
    returns the model's projections, with floor and ceiling. The source field
    says which, "actual" or "projection". A projection is not a result: never
    report one as points a player scored. Any other week returns an error
    naming the weeks that work. Regular season only.

    Returns status, source, season, week, position, scoring, and rows of rank,
    player, player_id, team, opponent and points (plus floor and ceiling for a
    projection), or an error message.
    """
    try:
        position = str(position).strip().upper()
        if position not in POSITIONS:
            raise ValueError(f"position must be one of {', '.join(POSITIONS)}, got {position!r}.")
        scoring = str(scoring).strip().lower()
        if scoring not in SCORING:
            raise ValueError(f"scoring must be one of {', '.join(SCORING)}, got {scoring!r}.")
        week = _as_int(week, "week")
        limit = _as_int(limit, "limit")
        if not 1 <= limit <= MAX_LIMIT:
            raise ValueError(f"limit must be from 1 to {MAX_LIMIT}, got {limit}.")

        with duckdb.connect(str(_DB_PATH), read_only=True, config={"enable_external_access": False}) as con:
            projected = _projection_week(con)
            latest = con.execute("SELECT max(season) FROM mart_player_week").fetchone()[0]
            if season is None:
                season = max(s for s in (latest, projected and projected[0]) if s is not None)
            season = _as_int(season, "season")

            # season_type, never the week number: regular seasons ran 17
            # weeks before 2021, so week 18 is a playoff week in those years.
            types = {
                t for (t,) in con.execute(
                    "SELECT DISTINCT season_type FROM mart_player_week WHERE season = ? AND week = ?",
                    [season, week],
                ).fetchall()
            }
            if "REG" in types:
                source = "actual"
                column = _ACTUAL_COLUMN[scoring]
                rows = con.execute(
                    f"SELECT player_name AS player, player_id, team, opponent_team AS opponent, "
                    f"{column} AS points FROM mart_player_week "
                    f"WHERE season = ? AND week = ? AND season_type = 'REG' AND position = ? "
                    f"ORDER BY points DESC, player_id LIMIT ?",
                    [season, week, position, limit],
                ).fetchall()
                names = ["player", "player_id", "team", "opponent", "points"]
            elif projected == (season, week):
                source = "projection"
                # Ordered by the scoring asked for, not the stored rank, which
                # follows proj_half and disagrees with proj_ppr on many rows.
                column = _PROJECTED_COLUMN[scoring]
                rows = con.execute(
                    f"SELECT player, player_id, team, opponent, {column} AS points, floor, ceiling "
                    f"FROM fantasy_projection WHERE season = ? AND week = ? AND position = ? "
                    f"ORDER BY points DESC, player_id LIMIT ?",
                    [season, week, position, limit],
                ).fetchall()
                names = ["player", "player_id", "team", "opponent", "points", "floor", "ceiling"]
            elif "POST" in types:
                raise ValueError(
                    f"{season} week {week} is a playoff week. rank_fantasy covers the regular season only."
                )
            else:
                played = con.execute(
                    "SELECT min(week), max(week) FROM mart_player_week WHERE season = ? AND season_type = 'REG'",
                    [season],
                ).fetchone()
                have = (f"Played regular season weeks in {season}: {played[0]} to {played[1]}."
                        if played[0] is not None else f"No played regular season weeks in {season}.")
                proj = (f" Projections exist for {projected[0]} week {projected[1]}."
                        if projected else " No projections are available.")
                raise ValueError(f"No fantasy data for {season} week {week}. {have}{proj}")

        result = {
            "status": "success",
            "source": source,
            "season": season,
            "week": week,
            "position": position,
            "scoring": scoring,
            "rows": [{"rank": i + 1, **dict(zip(names, row))} for i, row in enumerate(rows)],
        }
        if source == "projection" and scoring != "half":
            result["note"] = (
                "floor and ceiling are half PPR points whatever the scoring; "
                "points uses the scoring asked for."
            )
        return result
    except Exception as e:
        return {"status": "error", "error_message": str(e)}
