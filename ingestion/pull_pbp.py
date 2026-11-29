from datetime import date
from pathlib import Path
import argparse
import nflreadpy as nfl

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Raw stats like completion percentage, EPA and WPA are populated from 1999.
# The model floor is 2006, where air_yards and pass_location begin, but the
# marts cover the full span, so the pull does too.
FIRST_SEASON = 1999

# An NFL season labelled YYYY starts in September YYYY and ends in February
# YYYY+1, so the calendar year is only the season year from September onward.
SEASON_START_MONTH = 9


def current_season(today: date | None = None) -> int:
    """
    The season to treat as current.

    September to December gives the calendar year. January and February fall in
    the playoffs of the season that began the previous year. March to August is
    the offseason, where the most recently completed season is still the newest
    one with data, and that is also the previous year. So one comparison covers
    all three cases.
    """
    today = today or date.today()
    if today.month >= SEASON_START_MONTH:
        return today.year
    return today.year - 1


def default_seasons(today: date | None = None) -> list[int]:
    """
    Every season the marts cover, recomputed per run.

    Deliberately the whole range rather than just the newest season.
    ingestion/load_duckdb.py registers views by globbing data/raw, so a run
    sees exactly the seasons it pulled. On a laptop that directory has
    accumulated; in a fresh container it starts empty, and pulling one season
    there would quietly rebuild the marts with that season alone. The range
    also means no code has to change each September.
    """
    return list(range(FIRST_SEASON, current_season(today) + 1))

def pull_pbp(seasons: list[int]) -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    for season in seasons:
        df = nfl.load_pbp(seasons=[season])  # returns a Polars DataFrame
        out_path = RAW_DIR / f"pbp_{season}.parquet"
        df.write_parquet(out_path, compression="snappy")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seasons", type=int, nargs="+", default=default_seasons())
    args = parser.parse_args()
    pull_pbp(args.seasons)