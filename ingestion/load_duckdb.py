"""Register raw Parquet files as views in DuckDB."""
import duckdb
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "db" / "nfl.duckdb"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Each raw dataset is one file per season named "<prefix>_<season>.parquet",
# and becomes both a per-season view and one unified view named for the prefix.
# Adding a dataset here is all that is needed to expose it to dbt, which reads
# only the unified views through models/staging/sources.yml.
DATASETS = ["pbp", "player_stats", "ecr_weekly", "schedules"]


def register(conn, raw_dir: Path, prefix: str) -> int:
    """
    Register every season of one dataset, plus the unified view across them.

    The season comes off the right-hand side of the stem, not the left: a
    left-hand split would read "player_stats_2024" as season "stats".
    """
    seasons = sorted(raw_dir.glob(f"{prefix}_*.parquet"))
    for f in seasons:
        season = f.stem.rsplit("_", 1)[1]
        conn.execute(f"""
            CREATE OR REPLACE VIEW {prefix}_{season} AS
            SELECT * FROM read_parquet('{f}')
        """)
        print(f"  -> registered view: {prefix}_{season}")

    if not seasons:
        # Nothing pulled for this dataset. Creating the unified view anyway
        # would point it at a glob matching no files, and dbt would fail at
        # parse time with an error about the view rather than the missing pull.
        print(f"  !! no {prefix}_*.parquet in {raw_dir}, skipping unified view")
        return 0

    # union_by_name so a season that gained or lost a column still stacks.
    conn.execute(f"""
        CREATE OR REPLACE VIEW {prefix} AS
        SELECT * FROM read_parquet('{raw_dir}/{prefix}_*.parquet', union_by_name=true)
    """)
    print(f"  -> registered unified view: {prefix}")
    return len(seasons)


def load(db_path=DB_PATH, raw_dir=RAW_DIR, datasets=DATASETS):
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = duckdb.connect(str(db_path))
    for prefix in datasets:
        register(conn, raw_dir, prefix)
    conn.close()


if __name__ == "__main__":
    load()
