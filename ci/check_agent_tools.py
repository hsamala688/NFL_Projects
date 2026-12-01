"""Check the agent's tools against a fixture DuckDB, with no model involved.

Run from the repo root:  python ci/check_agent_tools.py

Everything an agent tool promises that does not need a model to verify: which
tables query_marts accepts and refuses, the row cap, and what the rendered
prompt tells the model. Builds its own DuckDB in a temp directory and points
agent.tools at it, so it needs neither data/raw/ nor db/.
"""
import re
import sys
import tempfile
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import agent.tools as tools  # noqa: E402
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
    con.execute(
        "CREATE TABLE fantasy_projection (season INTEGER, week INTEGER, player VARCHAR, "
        "player_id VARCHAR, position VARCHAR, proj_half DOUBLE)"
    )
    con.execute("INSERT INTO fantasy_projection VALUES (2026, 13, 'Receiver 0', '00-0000000', 'WR', 18.5)")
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

        print("query_marts: the row cap")
        r = tools.query_marts("SELECT * FROM mart_player_week")
        check("60 rows come back as 50", len(r.get("rows", [])) == tools.MAX_ROWS == 50, str(len(r.get("rows", []))))
        check("and say they were truncated", r.get("truncated") is True and "LIMIT" in r.get("note", ""))
        r = tools.query_marts("SELECT * FROM mart_player_week LIMIT 50")
        check("exactly 50 rows are not marked truncated", len(r.get("rows", [])) == 50 and "truncated" not in r)
        r = tools.query_marts("SELECT player_name FROM mart_player_week ORDER BY fpts_ppr DESC LIMIT 3")
        check("a small answer is untouched", len(r.get("rows", [])) == 3 and "truncated" not in r)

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

    print()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all agent tool checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
