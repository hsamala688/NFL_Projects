"""
Pull the NFL schedule from nflverse into data/raw.

Needed because the mart only contains weeks that have been played. A
projection targets `upcoming_week`, which by definition has no mart row, so
the opponent a player faces next week exists nowhere in the data this repo
already holds. The schedule is the only source for it.

Also the local answer to something ingestion/pull_ecr.py currently fetches at
runtime: it needs a gameday calendar to map scrape dates to weeks, and once
the schedule is a registered dataset that join can come from DuckDB instead of
the network.

Run from the repo root:
    python ingestion/pull_schedules.py
"""
from pathlib import Path
import argparse
import sys

import nflreadpy as nfl
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingestion.pull_pbp import current_season, default_seasons  # noqa: E402

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
FILE_PREFIX = "schedules"


def pull_schedules(seasons: list[int], raw_dir: Path = RAW_DIR) -> list[Path]:
    """
    One file per season, matching the convention the other loaders use so
    ingestion/load_duckdb.py picks it up from DATASETS with no other change.

    Both sides of each game are kept as separate rows, keyed by team, because
    every consumer so far wants "who does this team play in week N" rather
    than "who is home". That turns an opponent lookup into a join instead of a
    two-branch case.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    schedule = nfl.load_schedules()

    sides = [
        schedule.select(
            pl.col("season").cast(pl.Int32),
            pl.col("week").cast(pl.Int32),
            pl.col("game_type"),
            pl.col("gameday").cast(pl.Date),
            pl.col(team).alias("team"),
            pl.col(opponent).alias("opponent_team"),
            pl.lit(team == "home_team").alias("is_home"),
        )
        for team, opponent in (("home_team", "away_team"), ("away_team", "home_team"))
    ]
    rows = pl.concat(sides).drop_nulls(subset=["team", "opponent_team"])

    written = []
    for season in seasons:
        part = rows.filter(pl.col("season") == season).sort(["week", "team"])
        if part.height == 0:
            continue
        out_path = raw_dir / f"{FILE_PREFIX}_{season}.parquet"
        part.write_parquet(out_path, compression="snappy")
        written.append(out_path)
    print(f"  -> {len(written)} season files, {rows.height:,} team-games total")
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--seasons", type=int, nargs="+", default=default_seasons(),
        help=f"Seasons to write. Defaults to {default_seasons()[0]} through "
             f"{current_season()}.",
    )
    args = parser.parse_args()
    pull_schedules(args.seasons)
