"""
Pull FantasyPros expert consensus rankings from nflverse into data/raw.

This is the baseline PLAN.md calls "the baseline to beat", and three things
about the source are not obvious.

It needs `type="all"`. The default `type="draft"` is a single snapshot and
`type="week"` is today only, so neither can be backtested. `type="all"` is the
historical archive, within which the weekly pages begin 2020-10-16, so the
comparison starts around 2020 week 6 and cannot cover the full mart span.

There is no week column, only `scrape_date`, and the scrapes are Friday
dominant: 92 of 106 are Fridays, with a scatter of Thursday, Saturday, Tuesday
and Wednesday. A Friday scrape during week N sits after that week's Thursday
night game and before the Sunday slate, so it forecasts week N, not week N+1.
Getting that backwards would shift every ranking by a week and present as
mediocre consensus rather than as a bug.

ECR is a rank, not a projection. There are no projected points anywhere in the
file, so consensus supports rank correlation but not MAE.

Run from the repo root:
    python ingestion/pull_ecr.py
"""
from pathlib import Path
import argparse
import sys

import nflreadpy as nfl
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
FILE_PREFIX = "ecr_weekly"

# One page per fantasy skill position. weekly-op and weekly-idp are superflex
# and defensive slates that would duplicate players across pages.
WEEKLY_PAGES = ["weekly-qb", "weekly-rb", "weekly-wr", "weekly-te"]
POSITIONS = ["QB", "RB", "WR", "TE"]


def week_calendar() -> pl.DataFrame:
    """
    One row per distinct regular-season gameday, with its season and week.

    Taken from the real schedule rather than computed from a season start date.
    Arithmetic on dates would have to special-case the 2021 expansion from 17
    weeks to 18, Thursday and international openers, and 2020's rescheduled
    games, and an off-by-one in any of those is invisible downstream.
    """
    schedules = nfl.load_schedules()
    return (
        schedules.filter(pl.col("game_type") == "REG")
        .select(
            pl.col("season").cast(pl.Int32),
            pl.col("week").cast(pl.Int32),
            pl.col("gameday").cast(pl.Date),
        )
        .drop_nulls()
        .unique()
        .sort("gameday")
    )


# FantasyPros and nflverse abbreviate two franchises differently. Measured
# against mart_player_week over 31,518 matched player-weeks, these two renames
# account for 1,941 of 1,948 mismatches; the remaining 7 are genuinely stale
# ECR teams, including "FA" for a player who was a free agent at scrape time
# and then signed and played.
TEAM_RENAMES = {"JAC": "JAX", "LAR": "LA"}


def team_kickoffs() -> pl.DataFrame:
    """
    One row per (season, week, team) with that team's game date.

    Needed to tell whether a ranking was a prediction at all. The scrapes are
    Friday dominant and a Friday sits after that week's Thursday night game,
    so 7.11% of ECR rows ranked players whose own game had already kicked off.
    Those are not forecasts and must not be scored as if they were.
    """
    sched = nfl.load_schedules().filter(pl.col("game_type") == "REG")
    sides = [
        sched.select(
            pl.col("season").cast(pl.Int32),
            pl.col("week").cast(pl.Int32),
            pl.col(side).alias("team"),
            pl.col("gameday").cast(pl.Date).alias("kickoff"),
        )
        for side in ("home_team", "away_team")
    ]
    return pl.concat(sides).drop_nulls().unique()


def gsis_bridge() -> pl.DataFrame:
    """
    fantasypros_id to gsis_id, the key mart_player_week joins on.

    The ECR file carries fantasypros, sportsdata, yahoo and cbs ids but no
    gsis, so this table is a hard dependency rather than an enrichment.
    """
    ids = nfl.load_ff_playerids()
    return (
        ids.filter(
            pl.col("fantasypros_id").is_not_null() & pl.col("gsis_id").is_not_null()
        )
        .select(
            pl.col("fantasypros_id").cast(pl.Utf8),
            pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
        )
        .unique(subset=["fantasypros_id"])
    )


def map_to_weeks(ecr: pl.DataFrame, calendar: pl.DataFrame) -> pl.DataFrame:
    """
    Attach the season and week each scrape forecasts.

    A forward as-of join: each scrape_date takes the season and week of the
    earliest regular-season game on or after it. That states the rule directly,
    and it is why a Friday scrape lands on the week whose Sunday follows it
    while the two Saturday scrapes still land on their own week's late games.
    """
    return (
        ecr.sort("scrape_date")
        .join_asof(
            calendar,
            left_on="scrape_date",
            right_on="gameday",
            strategy="forward",
        )
        .drop("gameday")
    )


def pull_ecr(raw_dir: Path = RAW_DIR) -> list[Path]:
    raw_dir.mkdir(parents=True, exist_ok=True)

    archive = nfl.load_ff_rankings(type="all")
    ecr = (
        archive.filter(pl.col("page_type").is_in(WEEKLY_PAGES))
        .select(
            pl.col("id").cast(pl.Utf8).alias("fantasypros_id"),
            pl.col("player").alias("player_name"),
            pl.col("pos").alias("position"),
            pl.col("team"),
            pl.col("scrape_date").cast(pl.Date),
            pl.col("ecr").cast(pl.Float64),
            pl.col("sd").cast(pl.Float64),
            pl.col("best").cast(pl.Float64),
            pl.col("worst").cast(pl.Float64),
        )
        .filter(pl.col("position").is_in(POSITIONS) & pl.col("ecr").is_not_null())
    )

    ecr = ecr.with_columns(
        pl.col("team").replace(TEAM_RENAMES).alias("team")
    )
    ecr = map_to_weeks(ecr, week_calendar())
    ecr = ecr.join(gsis_bridge(), on="fantasypros_id", how="inner")
    ecr = ecr.drop_nulls(subset=["season", "week", "player_id"])

    # pre_kickoff is the honesty flag the comparison filters on. Strictly
    # before the game date, so a scrape taken on gameday counts as too late:
    # the schedule carries a date and not a time, and treating a same-day
    # scrape as a forecast would be assuming the favourable case.
    ecr = ecr.join(team_kickoffs(), on=["season", "week", "team"], how="left")
    ecr = ecr.with_columns(
        (pl.col("kickoff").is_not_null() & (pl.col("scrape_date") < pl.col("kickoff")))
        .alias("pre_kickoff")
    )

    # One rank per player per week. Four of the 102 mapped weeks carry two
    # scrapes, and the latest one wins rather than the best one: the latest is
    # the information genuinely available for a lineup decision, whereas
    # picking the better rank across two snapshots would quietly cherry-pick
    # in consensus's favour. A player can also appear twice within one scrape
    # after a mid-season trade, so ecr breaks the remaining tie deterministically
    # instead of leaving it to row order.
    ecr = ecr.sort(["scrape_date", "ecr"], descending=[True, False]).unique(
        subset=["player_id", "season", "week"], keep="first"
    )

    written = []
    for season in sorted(ecr["season"].unique().to_list()):
        part = ecr.filter(pl.col("season") == season).sort(["week", "ecr"])
        out_path = raw_dir / f"{FILE_PREFIX}_{season}.parquet"
        part.write_parquet(out_path, compression="snappy")
        print(f"  -> {out_path.name}: {part.height:,} rows, "
              f"weeks {part['week'].min()} to {part['week'].max()}")
        written.append(out_path)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.parse_args()
    pull_ecr()
