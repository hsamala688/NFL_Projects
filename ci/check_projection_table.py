"""Check that publish.py writes fantasy_projection the way the agent needs it.

Run from the repo root:  python ci/check_projection_table.py

The table is the agent's copy of the same rows the site serves (PLAN.md Phase
5, decision D), so what matters is that nothing changes on the way in: every
numeric column stays DOUBLE, every value comes back exactly as written, a
rerun replaces rather than appends, and a failed write leaves the previous
table instead of an empty one. Builds its own DuckDB in a temp directory, so
it needs neither data/raw/ nor db/.
"""
import json
import math
import sys
import tempfile
from pathlib import Path

import duckdb

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from serving.publish import (  # noqa: E402
    POSITIONS,
    PROJECTION_SCHEMA,
    PROJECTION_TABLE,
    to_json,
    write_local,
    write_projection_table,
)


def fixture(points: float) -> dict[str, list[dict]]:
    # 21.45 and 6.18 are the values that expose a FLOAT column: neither is
    # exactly representable in 32 bits, so a FLOAT round trip changes them.
    projections = {}
    for position in POSITIONS:
        projections[position] = [
            {
                "player": f"{position} Player {i}",
                "player_id": f"00-00{position}{i:03d}",
                "team": "DEN",
                "opponent": "KC",
                "position": position,
                "proj_std": points - i,
                "proj_half": points - i + 0.5,
                "proj_ppr": points - i + 1.0,
                "rank": i + 1,
                "floor": 6.18,
                "ceiling": 30.63,
            }
            for i in range(3)
        ]
    return projections


def read_back(con: duckdb.DuckDBPyConnection) -> list[dict]:
    cur = con.execute(f"SELECT * FROM {PROJECTION_TABLE} ORDER BY position, rank")
    names = [d[0] for d in cur.description]
    return [dict(zip(names, row)) for row in cur.fetchall()]


def main() -> int:
    failures = []

    def check(label, condition, detail=""):
        print(f"  {'ok  ' if condition else 'FAIL'} {label}{(' -> ' + detail) if detail else ''}")
        if not condition:
            failures.append(label)

    with tempfile.TemporaryDirectory() as tmp:
        con = duckdb.connect(str(Path(tmp) / "serving.duckdb"))

        print("first write")
        first = fixture(21.45)
        written = write_projection_table(con, 2026, 13, first)
        check("returns the row count", written == 12, str(written))

        types = {name: t for name, t, *_ in con.execute(f"DESCRIBE {PROJECTION_TABLE}").fetchall()}
        check("every column carries its declared type", types == PROJECTION_SCHEMA, str(types))
        # Asserted independently of PROJECTION_SCHEMA. The line above compares
        # the schema to itself, so a schema edited to FLOAT would still pass it.
        numeric = ("proj_std", "proj_half", "proj_ppr", "floor", "ceiling")
        check("every numeric column is DOUBLE",
              all(types.get(c) == "DOUBLE" for c in numeric),
              str({c: types.get(c) for c in numeric}))

        rows = read_back(con)
        check("season and week are stamped on every row",
              all(r["season"] == 2026 and r["week"] == 13 for r in rows))
        expected = sorted(
            ({**r, "season": 2026, "week": 13} for pos in POSITIONS for r in first[pos]),
            key=lambda r: (r["position"], r["rank"]),
        )
        check("every value round trips exactly", rows == expected,
              "" if rows == expected else f"first mismatch: {next(a for a, b in zip(rows, expected) if a != b)}")
        per_position = {p: sum(r["position"] == p for r in rows) for p in POSITIONS}
        check("3 rows per position", set(per_position.values()) == {3}, str(per_position))

        print("second write")
        write_projection_table(con, 2026, 14, fixture(18.0))
        rows = read_back(con)
        check("a rerun replaces rather than appends", len(rows) == 12, str(len(rows)))
        check("and carries the new week", {r["week"] for r in rows} == {14})

        print("failed write")
        broken = fixture(9.0)
        broken["TE"][2]["rank"] = "not a rank"
        try:
            write_projection_table(con, 2026, 15, broken)
            raised = False
        except Exception:
            raised = True
        check("a bad row raises", raised)
        rows = read_back(con)
        check("and leaves the previous table intact",
              len(rows) == 12 and {r["week"] for r in rows} == {14},
              f"{len(rows)} rows, weeks {sorted({r['week'] for r in rows})}")
        con.close()

    print("artifact JSON")
    check("an ordinary payload round trips", json.loads(to_json({"a": 1.5})) == {"a": 1.5})
    for bad in (math.nan, math.inf):
        try:
            to_json({"floor": bad})
            raised = False
        except ValueError:
            raised = True
        check(f"a {bad} value raises instead of writing invalid JSON", raised)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        payload = {"manifest": {"artifact_path": "runs/2026-w12/"}, "fantasy_projections": {"QB": [{"floor": math.nan}]}}
        try:
            write_local(payload, out)
        except ValueError:
            pass
        check("a NaN payload never moves the pointer", not (out / "latest" / "manifest.json").exists())

    print()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all projection table checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
