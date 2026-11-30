"""
Pull weekly player stats from nflverse into data/raw.

This is the spine of mart_player_week. Unlike the CPOE work, nothing here is
derived from play-by-play: load_player_stats already arrives aggregated to one
row per player per week, with fantasy points precomputed. Deriving the same
numbers from pbp would mean reimplementing every scoring rule nflverse already
applies, and getting a different answer than every other consumer of the data.

Run from the repo root:
    python ingestion/pull_player_stats.py
    python ingestion/pull_player_stats.py --seasons 2024 2025
"""
from pathlib import Path
import argparse
import sys

import nflreadpy as nfl

# Running this as a script puts ingestion/ on sys.path rather than the repo
# root, so the shared season helpers are not importable without this. The same
# insert is in flows/nfl_pipeline.py for the same reason.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingestion.pull_pbp import current_season, default_seasons  # noqa: E402

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Weekly stats carry fantasy_points and fantasy_points_ppr from 1999, the same
# floor as the play-by-play pull, so both datasets cover an identical span and
# a join on (player_id, season, week) never silently loses early seasons.
FILE_PREFIX = "player_stats"


def pull_player_stats(seasons: list[int], raw_dir: Path = RAW_DIR) -> list[Path]:
    """
    Write one parquet file per season, named to match the pbp convention.

    One file per season rather than one combined file, because
    ingestion/load_duckdb.py builds its unified views by globbing this
    directory. A single rolling file would have to be rewritten in full every
    Tuesday; per-season files mean a re-pull of 2025 touches only 2025.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)

    written = []
    for season in seasons:
        df = nfl.load_player_stats(seasons=[season])  # Polars DataFrame
        out_path = raw_dir / f"{FILE_PREFIX}_{season}.parquet"
        df.write_parquet(out_path, compression="snappy")
        print(f"  -> {out_path.name}: {df.height:,} rows")
        written.append(out_path)
    return written


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--seasons",
        type=int,
        nargs="+",
        default=default_seasons(),
        help=(
            "Seasons to pull. Defaults to the full span the marts cover, "
            f"{default_seasons()[0]} through {current_season()}."
        ),
    )
    args = parser.parse_args()
    pull_player_stats(args.seasons)
