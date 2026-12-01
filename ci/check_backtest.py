"""
Guard the backtest harness's guarantees, on a fixture built at runtime.

ci/check_imports.py proves the repo installs and imports. This proves the
harness still refuses to leak, which is a different claim and the one that
matters most: two separate leaks were found while building Phase 4, and each
would have surfaced as an excellent result rather than as an error.

    drop(columns=[TARGET])  withheld the answer and left every input to it.
                            A predictor applying the scoring formula to the
                            predicted week's own box score scored within-week
                            Spearman 0.9867 against consensus's 0.450 to 0.670.

    the usage filter        returned NULL rather than 0 for a player with one
                            week in a season, and behaved only because
                            NaN > 0 is false.

No real data is used, and that is deliberate rather than a compromise.
data/raw/ and db/ are both gitignored, so CI has neither, and committing a
fixture parquet would reintroduce exactly what the Phase 2d history purge
removed. A DuckDB file built in a temp directory per run costs milliseconds and
exercises the real SQL, so the RANGE window and the coalesce are tested rather
than described.

Run from the repo root:
    python ci/check_backtest.py
"""
import sys
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import ml.backtest as bt  # noqa: E402
import ml.fantasy_model as fm  # noqa: E402

# Columns the mart query reads, beyond the ones set per row below.
ZERO_COLUMNS = [
    "carries", "passing_yards", "rushing_yards", "receiving_yards",
    "passing_tds", "rushing_tds", "receiving_tds",
    "air_yards_share",
]

# (player, week, targets, receptions, points). Hand-built so every expected
# value below can be checked by eye.
#
# B is the row that distinguishes RANGE from ROWS. He appears in weeks 1, 2, 4
# and 7, so at week 7 the previous 3 CALENDAR weeks are 4, 5 and 6 and only
# week 4 counts, giving 1. The previous 3 ROWS would be weeks 1, 2 and 4,
# giving 3. C appears once, which is the case that returned NULL before the
# coalesce.
FIXTURE = [
    ("A", 1, 5, 4, 10.0), ("A", 2, 6, 5, 12.0),
    ("A", 3, 7, 6, 14.0), ("A", 4, 8, 7, 16.0),
    ("B", 1, 3, 2, 6.0), ("B", 2, 4, 3, 8.0),
    ("B", 4, 5, 4, 20.0), ("B", 7, 6, 5, 30.0),
    ("C", 5, 2, 1, 4.0),
    # D is on CCC, whose schedule stops at week 4, so a week 6 slate must
    # exclude him: a team with no game that week has nothing to project.
    ("D", 3, 4, 3, 9.0), ("D", 4, 5, 4, 11.0), ("D", 5, 6, 5, 13.0),
]

# AAA plays every week; CCC's season stops after week 4.
SCHEDULE = (
    [("AAA", "BBB", week) for week in range(1, 9)]
    + [("CCC", "BBB", week) for week in range(1, 5)]
)


def build_fixture(db_path: Path) -> None:
    """A mart and an ECR table with exactly the shape the loader expects."""
    rows = []
    for player, week, targets, receptions, points in FIXTURE:
        row = {
            "player_id": player,
            "player_name": f"Player {player}",
            "position": "WR",
            "season": 2024,
            "week": week,
            "season_type": "REG",
            "team": "AAA",
            "opponent_team": "BBB",
            "attempts": 0,
            "targets": targets,
            "receptions": receptions,
            "target_share": 0.2,
            "wopr": 0.5,
            bt.TARGET: points,
        }
        row["team"] = "CCC" if player == "D" else "AAA"
        row.update({column: 0 for column in ZERO_COLUMNS})
        rows.append(row)

    # One ECR row, pre-kickoff, so consensus_evaluable has something to keep
    # and something to reject.
    ecr = pd.DataFrame(
        [
            {"player_id": "A", "season": 2024, "week": 4, "ecr": 12.0, "pre_kickoff": True},
            {"player_id": "B", "season": 2024, "week": 7, "ecr": 30.0, "pre_kickoff": False},
        ]
    )

    schedules = pd.DataFrame(
        [
            {"season": 2024, "week": week, "game_type": "REG",
             "team": team, "opponent_team": opponent, "is_home": True}
            for team, opponent, week in SCHEDULE
        ]
    )

    con = duckdb.connect(str(db_path))
    con.register("mart_df", pd.DataFrame(rows))
    con.register("ecr_df", ecr)
    con.register("sched_df", schedules)
    con.execute("CREATE TABLE mart_player_week AS SELECT * FROM mart_df")
    con.execute("CREATE TABLE ecr_weekly AS SELECT * FROM ecr_df")
    con.execute("CREATE TABLE schedules AS SELECT * FROM sched_df")
    con.close()


class Cheat:
    name = "cheat"
    def fit(self, history): pass
    def predict(self, upcoming): return upcoming[bt.TARGET]


class BoxScore:
    name = "box_score"
    def fit(self, history): pass
    def predict(self, upcoming): return upcoming["receiving_yards"]


def main() -> int:
    failures = []

    def check(label, condition, detail=""):
        print(f"  {'ok  ' if condition else 'FAIL'} {label}{(' -> ' + detail) if detail else ''}")
        if not condition:
            failures.append(label)

    with tempfile.TemporaryDirectory() as tmp:
        db_path = Path(tmp) / "fixture.duckdb"
        build_fixture(db_path)
        df = bt.load_player_weeks(db_path)

        print("prior_usage_weeks, the window that must be RANGE and not ROWS")
        usage = {
            (r.player_id, r.week): r.prior_usage_weeks
            for r in df.itertuples()
        }
        check("A week 4 sees weeks 1-3", usage[("A", 4)] == 3, str(usage[("A", 4)]))
        check("B week 7 sees only week 4, not 3 rows back",
              usage[("B", 7)] == 1, str(usage[("B", 7)]))
        check("C week 5 is 0 and not NULL",
              usage[("C", 5)] == 0 and pd.notna(usage[("C", 5)]), str(usage[("C", 5)]))

        print("\nevaluability")
        rows = bt.evaluable(df)
        keys = set(zip(rows["player_id"], rows["week"]))
        check("week 1 never evaluable", ("A", 1) not in keys and ("B", 1) not in keys)
        check("single-appearance player excluded", ("C", 5) not in keys)
        check("B week 7 evaluable on one prior week", ("B", 7) in keys)

        print("\nconsensus population")
        restricted = bt.consensus_evaluable(df)
        rkeys = set(zip(restricted["player_id"], restricted["week"]))
        check("pre_kickoff=False row rejected", ("B", 7) not in rkeys)
        check("pre_kickoff=True row kept", ("A", 4) in rkeys)

        print("\nthe harness withholds the answer and its inputs")
        try:
            bt.walk_forward(df, [Cheat()], 2024)
            check("target unreadable", False)
        except KeyError as e:
            check("target unreadable", True, f"KeyError {e}")
        try:
            bt.walk_forward(df, [BoxScore()], 2024)
            check("box score unreadable", False)
        except KeyError as e:
            check("box score unreadable", True, f"KeyError {e}")

        outcomes = {
            "receptions", "targets", "receiving_yards", "receiving_tds",
            "rushing_yards", "rushing_tds", "passing_yards", "passing_tds",
            "attempts", "carries", "target_share", "wopr", bt.TARGET,
        }
        check("allowlist names no outcome column",
              not (outcomes & set(bt.PRE_KICKOFF_COLUMNS)))

        print("\nthe leak assertion is reachable")
        times = sorted(bt.evaluable(df)["time_index"].unique())
        hit = False
        for t in times:
            history = df[df["time_index"] <= t]  # the bug: <= rather than <
            upcoming = bt.evaluable(df)
            upcoming = upcoming[upcoming["time_index"] == t]
            if len(upcoming) and history["time_index"].max() >= upcoming["time_index"].min():
                hit = True
                break
        check("a <= history filter would be caught", hit)

        print("\nthe baseline averages appearances, not calendar weeks")
        preds = bt.walk_forward(df, [bt.Last3Appearances()], 2024)
        got = preds[(preds["player_id"] == "B") & (preds["week"] == 7)]["predicted"]
        # B's last 3 appearances before week 7 are weeks 1, 2 and 4:
        # (6 + 8 + 20) / 3 = 11.333...
        check("B week 7 averages weeks 1, 2 and 4",
              len(got) == 1 and abs(float(got.iloc[0]) - 34.0 / 3.0) < 1e-9,
              f"{float(got.iloc[0]):.4f}" if len(got) else "missing")

        print("\nfeatures ignore their own week's outcome")
        base = fm.build_features(df).set_index(fm.KEYS)
        perturbed = df.copy()
        mask = (perturbed["player_id"] == "A") & (perturbed["week"] == 2)
        perturbed.loc[mask, bt.TARGET] += 100.0
        after = fm.build_features(perturbed).set_index(fm.KEYS)
        own = ("A", 2024, 2)
        later = ("A", 2024, 3)
        same = base.loc[own].equals(after.loc[own])
        moved = not base.loc[later].equals(after.loc[later])
        check("its own feature row is unchanged", same)
        check("a later feature row does move", moved)
        check("no raw outcome among FEATURES", not (outcomes & set(fm.FEATURES)))

        print("\nprojection rows satisfy the frozen contract")
        # The fixture is too small to train a useful model, which does not
        # matter: the contract is arithmetic on whatever the heads emit. This
        # invariant is what caught the 2b float32 bug recurring, where
        # predict() returned float32, np.round preserved the dtype, and
        # proj_half serialized as 12.170000076293945 while breaking the
        # identity by 1.9e-06.
        model = fm.FantasyModel(fm.build_features(df), refit_every=1,
                                full_outputs=True)
        model.fit(df)
        proj = model.project(bt.evaluable(df))
        check("columns match the contract order",
              list(proj.columns) == fm.CONTRACT_COLUMNS)
        lhs = proj["proj_ppr"] - proj["proj_std"]
        rhs = 2 * (proj["proj_half"] - proj["proj_std"])
        worst = float((lhs - rhs).abs().max())
        check("proj_ppr - proj_std is exactly twice proj_half - proj_std",
              worst <= 1e-9, f"max diff {worst:.1e}")
        check("implied receptions never negative", bool((lhs >= 0).all()))
        check("proj_std <= proj_half <= proj_ppr",
              bool(((proj["proj_std"] <= proj["proj_half"])
                    & (proj["proj_half"] <= proj["proj_ppr"])).all()))
        for column in ("proj_std", "proj_half", "proj_ppr", "floor", "ceiling"):
            check(f"{column} is float64, not float32",
                  proj[column].dtype == "float64", str(proj[column].dtype))
        blob = __import__("json").dumps(proj.to_dict(orient="records"), default=float)
        check("no float32 expansion in JSON", "0000000" not in blob)
        check("no negative zero in JSON", "-0.0," not in blob and not blob.endswith("-0.0"))

        print("\na synthesized slate matches what the real rows produce")
        # The one place production and the backtest genuinely differ. The
        # harness takes upcoming rows from the mart because the week happened;
        # a projection targets a week with no mart row, so the slate is built.
        # If the synthetic path computed features differently, every published
        # projection would be computed unlike anything the backtest validated.
        slate6 = fm.upcoming_slate(2024, 6, db_path)
        on_slate = set(slate6["player_id"])
        check("candidates come from the previous 3 weeks",
              on_slate == {"A", "B", "C"}, str(sorted(on_slate)))
        check("a team with no game that week is excluded", "D" not in on_slate)
        check("opponent comes from the schedule",
              set(slate6["opponent_team"]) == {"BBB"})
        check("outcome columns are NaN, not zero",
              bool(slate6[bt.TARGET].isna().all()))

        # Rebuild week 4 as if it had not happened, and require identical
        # features for the players present both ways.
        t4 = int(df.loc[df["week"] == 4, "time_index"].iloc[0])
        slate4 = fm.upcoming_slate(2024, 4, db_path)
        rebuilt = bt.add_time_index(pd.concat(
            [df[df["time_index"] < t4].drop(columns=["time_index"]), slate4],
            ignore_index=True,
        ))
        real_f = fm.build_features(df).set_index(fm.KEYS)
        syn_f = fm.build_features(rebuilt).set_index(fm.KEYS)
        shared = [k for k in syn_f.index if k[2] == 4 and k in real_f.index]
        check("the rebuilt week has rows to compare", len(shared) > 0,
              f"{len(shared)} shared")
        if shared:
            x = real_f.loc[shared, fm.FEATURES].to_numpy(float)
            y = syn_f.loc[shared, fm.FEATURES].to_numpy(float)
            both_nan = np.isnan(x) & np.isnan(y)
            same_nan = (np.isnan(x) == np.isnan(y)).all()
            worst = float(np.abs(np.where(both_nan, 0.0, x - y)).max())
            check("synthetic features are identical to the real ones",
                  same_nan and worst <= 1e-12, f"max diff {worst:.1e}")

    print()
    if failures:
        print(f"{len(failures)} check(s) failed")
        return 1
    print("all backtest guarantees hold")
    return 0


if __name__ == "__main__":
    sys.exit(main())
