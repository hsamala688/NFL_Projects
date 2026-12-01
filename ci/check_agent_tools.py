"""Check the agent's tools against a fixture DuckDB, with no model involved.

Run from the repo root:  python ci/check_agent_tools.py

Everything an agent tool promises that does not need a model to verify: which
tables query_marts accepts and refuses, the row cap, what the rendered prompt
tells the model, how rank_fantasy resolves a week and orders its rows, that
evidence capture records any tool's rows, and that the instruction tells the
model about every tool it has. Builds its own DuckDB in a temp directory and points
agent.tools at it, so it needs neither data/raw/ nor db/.
"""
import re
import sys
import tempfile
import time
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import agent.tools as tools  # noqa: E402
from agent.agent import INSTRUCTION, root_agent  # noqa: E402
from agent.respond import _evidence_for  # noqa: E402
from agent.semantic_layer import COLUMNS, QUERYABLE_VIEWS, render_for_prompt  # noqa: E402


def build_fixture(db_path: Path) -> None:
    con = duckdb.connect(str(db_path))
    con.execute("CREATE TABLE mart_qb_season (season INTEGER, passer_player_name VARCHAR, avg_epa DOUBLE)")
    con.execute("INSERT INTO mart_qb_season VALUES (2023, 'B.Purdy', 0.278), (2023, 'J.Allen', 0.2)")
    con.execute(
        "CREATE TABLE mart_player_week (player_id VARCHAR, player_name VARCHAR, position VARCHAR, "
        "season INTEGER, week INTEGER, season_type VARCHAR, team VARCHAR, opponent_team VARCHAR, "
        "receptions INTEGER, target_share DOUBLE, fpts_std DOUBLE, fpts_half_ppr DOUBLE, fpts_ppr DOUBLE)"
    )
    # 60 receivers in one week, so a SELECT * crosses the 50 row cap.
    con.executemany(
        "INSERT INTO mart_player_week VALUES (?, ?, 'WR', 2026, 12, 'REG', 'DEN', 'KC', ?, ?, ?, ?, ?)",
        [
            (f"00-{i:07d}", f"Receiver {i}", i % 9, 0.1, 20.0 - i * 0.1,
             20.0 - i * 0.1 + 0.5 * (i % 9), 20.0 - i * 0.1 + (i % 9))
            for i in range(60)
        ],
    )
    pw = ("INSERT INTO mart_player_week VALUES (?, ?, ?, ?, ?, ?, 'DEN', 'KC', ?, 0.1, ?, ?, ?)")
    con.executemany(pw, [
        # Two tight ends tied on every format: order must fall back to player_id.
        ("00-TIE0002", "Tie B", "TE", 2026, 12, "REG", 2, 10.0, 11.0, 12.0),
        ("00-TIE0001", "Tie A", "TE", 2026, 12, "REG", 2, 10.0, 11.0, 12.0),
        # Before 2021 the regular season was 17 weeks, so week 18 is a playoff week.
        ("00-OLD0001", "Old Receiver", "WR", 2020, 17, "REG", 5, 9.0, 11.5, 14.0),
        ("00-OLD0001", "Old Receiver", "WR", 2020, 18, "POST", 5, 9.0, 11.5, 14.0),
    ])
    con.execute(
        "CREATE TABLE fantasy_projection (season INTEGER, week INTEGER, player VARCHAR, "
        "player_id VARCHAR, team VARCHAR, opponent VARCHAR, position VARCHAR, proj_std DOUBLE, "
        "proj_half DOUBLE, proj_ppr DOUBLE, rank INTEGER, floor DOUBLE, ceiling DOUBLE)"
    )
    # Half PPR order P1, P2, P3; PPR order P1, P3, P2; standard order P2, P1, P3.
    # The stored rank follows half PPR, as the real table's does.
    con.executemany(
        "INSERT INTO fantasy_projection VALUES (2026, 13, ?, ?, 'DEN', 'KC', 'WR', ?, ?, ?, ?, ?, ?)",
        [
            ("Receiver 0", "00-0000000", 15.0, 17.0, 19.0, 1, 6.0, 28.0),
            ("Projected Two", "00-PROJ002", 16.0, 16.5, 17.0, 2, 7.0, 25.0),
            ("Projected Three", "00-PROJ003", 12.0, 15.0, 18.0, 3, 4.0, 27.0),
        ],
    )
    # Real, readable, and not on the whitelist.
    con.execute("CREATE TABLE stg_pbp (play_id INTEGER)")
    con.execute("INSERT INTO stg_pbp VALUES (1)")
    con.close()


def main() -> int:
    failures = []

    def check(label, condition, detail=""):
        print(f"  {'ok  ' if condition else 'FAIL'} {label}{(' -> ' + detail) if detail else ''}")
        if not condition:
            failures.append(label)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "serving.duckdb"
        build_fixture(db_path)
        tools._DB_PATH = db_path

        print("query_marts: what it accepts and refuses")
        for view in ("mart_player_week", "fantasy_projection", "mart_qb_season"):
            r = tools.query_marts(f"SELECT * FROM {view} LIMIT 1")
            check(f"{view} is readable", r["status"] == "success", r.get("error_message", ""))
        r = tools.query_marts(
            "SELECT p.player, p.proj_half, w.fpts_half_ppr FROM fantasy_projection p "
            "JOIN mart_player_week w USING (player_id)"
        )
        check("a projection joins to history in one query", r["status"] == "success" and len(r.get("rows", [])) == 1,
              r.get("error_message", str(r.get("rows"))))
        r = tools.query_marts("SELECT * FROM stg_pbp")
        check("a real table off the whitelist is refused", r["status"] == "error")
        r = tools.query_marts("SELECT * FROM read_csv('/etc/hosts')")
        check("a table function is refused", r["status"] == "error")
        r = tools.query_marts("DROP TABLE mart_player_week")
        check("a non-SELECT is refused", r["status"] == "error")
        # A CTE name only shadows a table where that CTE is in scope.
        r = tools.query_marts(
            "SELECT * FROM stg_pbp, (WITH stg_pbp AS (SELECT 1 AS z) SELECT * FROM stg_pbp) q"
        )
        check("a CTE in a subquery does not launder an outer table", r["status"] == "error", str(r))
        r = tools.query_marts("WITH a AS (SELECT * FROM stg_pbp), stg_pbp AS (SELECT 2 AS z) SELECT * FROM a")
        check("a later CTE does not launder an earlier reference", r["status"] == "error", str(r))
        r = tools.query_marts("WITH a AS (SELECT 1) SELECT * FROM query('SELECT * FROM stg_pbp') AS a")
        check("a table function aliased to a CTE name is refused", r["status"] == "error", str(r))
        r = tools.query_marts(
            "WITH top AS (SELECT * FROM mart_qb_season), best AS (SELECT * FROM top) "
            "SELECT * FROM best WHERE season IN (SELECT season FROM top)"
        )
        check("ordinary CTEs still work", r["status"] == "success", r.get("error_message", ""))
        r = tools.query_marts(
            "WITH RECURSIVE n AS (SELECT 1 AS i UNION ALL SELECT i + 1 FROM n WHERE i < 3) "
            "SELECT count(*) AS c FROM n"
        )
        check("a recursive CTE still works", r["status"] == "success", r.get("error_message", ""))

        print("query_marts: the time limit")
        saved_timeout, tools.QUERY_TIMEOUT_S = tools.QUERY_TIMEOUT_S, 0.5
        started = time.monotonic()
        # 64^7 rows: hours of work if nothing stops it.
        r = tools.query_marts(
            "SELECT count(*) FROM " + ", ".join(f"mart_player_week t{i}" for i in range(7))
        )
        elapsed = time.monotonic() - started
        tools.QUERY_TIMEOUT_S = saved_timeout
        check("a runaway query is stopped", r["status"] == "error" and "was stopped" in r.get("error_message", ""),
              str(r))
        check("close to the limit", elapsed < 5, f"{elapsed:.1f}s")
        r = tools.query_marts("SELECT count(*) AS n FROM mart_player_week")
        check("the connection is usable after a stop", r["status"] == "success", r.get("error_message", ""))

        print("query_marts: the row cap")
        r = tools.query_marts("SELECT * FROM mart_player_week")
        check("a 64 row result comes back as 50", len(r.get("rows", [])) == tools.MAX_ROWS == 50, str(len(r.get("rows", []))))
        check("and say they were truncated", r.get("truncated") is True and "LIMIT" in r.get("note", ""))
        r = tools.query_marts("SELECT * FROM mart_player_week LIMIT 50")
        check("exactly 50 rows are not marked truncated", len(r.get("rows", [])) == 50 and "truncated" not in r)
        r = tools.query_marts("SELECT player_name FROM mart_player_week ORDER BY fpts_ppr DESC LIMIT 3")
        check("a small answer is untouched", len(r.get("rows", [])) == 3 and "truncated" not in r)

        print("rank_fantasy: resolving the week")
        r = tools.rank_fantasy("WR", 12, "ppr", season=2026, limit=5)
        check("a played week returns actuals", r.get("source") == "actual", r.get("error_message", ""))
        expected = [f"Receiver {i}" for i in sorted(range(60), key=lambda i: (-(20.0 - i * 0.1 + (i % 9)), f"00-{i:07d}"))[:5]]
        check("ordered by the scoring asked for", [x["player"] for x in r.get("rows", [])] == expected,
              str([x["player"] for x in r.get("rows", [])]))
        check("ranks run 1 to 5", [x["rank"] for x in r.get("rows", [])] == [1, 2, 3, 4, 5])
        std = tools.rank_fantasy("WR", 12, "std", season=2026, limit=3)
        check("standard scoring orders differently", [x["player"] for x in std["rows"]] == ["Receiver 0", "Receiver 1", "Receiver 2"],
              str([x["player"] for x in std["rows"]]))
        check("season defaults to the newest", tools.rank_fantasy("WR", 12).get("season") == 2026)
        check("inputs are case insensitive", tools.rank_fantasy("wr", 12, "PPR").get("status") == "success")

        r = tools.rank_fantasy("WR", 13, "ppr")
        check("the projected week returns projections", r.get("source") == "projection", r.get("error_message", ""))
        check("re-ranked by PPR, not the stored half PPR rank",
              [x["player_id"] for x in r.get("rows", [])] == ["00-0000000", "00-PROJ003", "00-PROJ002"],
              str([x["player_id"] for x in r.get("rows", [])]))
        check("projections carry floor and ceiling", all({"floor", "ceiling"} <= set(x) for x in r.get("rows", [])))
        check("and say floor and ceiling are half PPR", "half PPR" in r.get("note", ""))
        r = tools.rank_fantasy("WR", 13)
        check("half PPR follows the stored order",
              [x["player_id"] for x in r["rows"]] == ["00-0000000", "00-PROJ002", "00-PROJ003"])
        check("and needs no note", "note" not in r)
        check("every result says what it is",
              all(k in r for k in ("source", "season", "week", "position", "scoring")))

        print("rank_fantasy: what it refuses")
        r = tools.rank_fantasy("WR", 14)
        check("another week names the weeks that work",
              r["status"] == "error" and "12 to 12" in r["error_message"] and "week 13" in r["error_message"],
              r.get("error_message", ""))
        r = tools.rank_fantasy("WR", 18, season=2020)
        check("a pre-2021 week 18 is a playoff week", r["status"] == "error" and "playoff" in r["error_message"],
              r.get("error_message", ""))
        check("its week 17 is regular season", tools.rank_fantasy("WR", 17, season=2020).get("source") == "actual")
        for label, args, needle in [
            ("a bad position lists the valid ones", ("K", 12), "QB, RB, WR, TE"),
            ("a bad scoring lists the valid ones", ("WR", 12, "full"), "std, half, ppr"),
            ("a limit of 0 is refused", ("WR", 12, "half", 2026, 0), "1 to 30"),
            ("a limit of 31 is refused", ("WR", 12, "half", 2026, 31), "1 to 30"),
            ("a fractional week is refused", ("WR", 12.5), "whole number"),
        ]:
            r = tools.rank_fantasy(*args)
            check(label, r["status"] == "error" and needle in r["error_message"], r.get("error_message", ""))
        r = tools.rank_fantasy("TE", 12, "half", season=2026)
        check("ties come out in player_id order",
              [x["player_id"] for x in r["rows"]] == ["00-TIE0001", "00-TIE0002"],
              str([x["player_id"] for x in r["rows"]]))

        print("evidence capture")
        r = tools.rank_fantasy("WR", 13, "ppr")
        ev = _evidence_for("rank_fantasy", {"position": "WR", "week": 13, "scoring": "ppr"}, r)
        check("a rank_fantasy result is evidence", ev is not None and ev.rows == r["rows"])
        check("whose query says it is a projection", ev is not None and "projection, 2026 week 13" in ev.query,
              ev.query if ev else "")
        ev = _evidence_for("run_cpoe", {"season": 2025}, {"status": "success", "rows": [{"player": "D.Maye"}], "play_count": 9})
        check("run_cpoe keeps its old query form", ev is not None and ev.query == "run_cpoe(season=2025)", ev.query if ev else "")
        check("an error result is not evidence", _evidence_for("rank_fantasy", {}, {"status": "error", "error_message": "x"}) is None)
        check("a result without rows is not evidence", _evidence_for("get_definition", {}, {"result": "text"}) is None)

    with tempfile.TemporaryDirectory() as tmp:
        # A database from before item 3: no fantasy_projection at all.
        db_path = Path(tmp) / "old.duckdb"
        con = duckdb.connect(str(db_path))
        con.execute("CREATE TABLE mart_player_week AS SELECT 'x' AS player_id, 'X' AS player_name, 'WR' AS position, "
                    "2026 AS season, 12 AS week, 'REG' AS season_type, 'DEN' AS team, 'KC' AS opponent_team, "
                    "1.0 AS fpts_std, 1.5 AS fpts_half_ppr, 2.0 AS fpts_ppr")
        con.close()
        tools._DB_PATH = db_path
        print("rank_fantasy: a database without the projection table")
        check("played weeks still work", tools.rank_fantasy("WR", 12).get("source") == "actual")
        r = tools.rank_fantasy("WR", 13)
        check("the upcoming week is an error, not a crash",
              r["status"] == "error" and "No projections are available" in r["error_message"], r.get("error_message", ""))

    print("the rendered prompt")
    prompt = render_for_prompt()
    check("the whitelist and the column dictionary agree", set(COLUMNS) == set(QUERYABLE_VIEWS))
    check("every queryable view is named in the prompt", all(v in prompt for v in QUERYABLE_VIEWS))
    years = re.findall(r"1999 to 20\d\d", prompt)
    check("no meaning names an end year", not years, str(years))
    # Checked per view section, since a name can be hidden in one table and
    # shown in another: game_id is long tail in mart_player_week and a real
    # column description in int_qb_plays.
    sections = {s.split("\n", 1)[0].strip(): s for s in prompt.split("\n## ")[1:]}
    hidden = {v: [n for n, m in cols.items() if m.get("in_prompt") is False] for v, cols in COLUMNS.items()}
    leaked = [f"{v}.{n}" for v, names in hidden.items() for n in names
              if re.search(rf"^- {n}: ", sections.get(v, ""), re.M)]
    check("columns kept out of the prompt are not described there",
          any(hidden.values()) and not leaked, str(leaked))
    check("but are listed as queryable in their own section",
          all(n in sections.get(v, "") for v, names in hidden.items() for n in names))
    check("and get_definition still finds them", "air yards share" in tools.get_definition("wopr"))

    print("the agent's instruction")
    # A registered tool the rules never mention is how rank_fantasy sat unused
    # between items 4 and 5: the model had it and was never told when to call it.
    names = [t.__name__ for t in root_agent.tools]
    unnamed = [n for n in names if f"{n}(" not in INSTRUCTION.split("# NFL schema")[0]]
    check("every registered tool is named in the tool choice rules", not unnamed, str(unnamed))
    check("the role covers all four fantasy positions", "QB, RB, WR and TE" in INSTRUCTION.split("\n", 1)[0])
    check("projections must be labeled as projections",
          "'projected'" in INSTRUCTION and "never present one as points" in INSTRUCTION)
    check("kickers and defenses are marked out of scope", "kickers and team defenses" in INSTRUCTION)
    years = re.findall(r"1999 to 20\d\d|through 20\d\d", INSTRUCTION)
    check("the instruction names no end year either", not years, str(years))

    print()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all agent tool checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
