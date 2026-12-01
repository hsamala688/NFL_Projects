"""
Snapshot Sleeper's trending adds and drops, the Phase 4b sentiment source.

Unlike every other loader here, this one cannot be re-run to reproduce its
output. Sleeper's trending endpoint serves a window ending now and retains
exactly 168 hours, measured: counts rise monotonically to lookback_hours=168
and are byte-identical at 192 and 336. Nothing in nflverse archives it. So
there is no history to backfill, and a week not snapshotted is gone.

That is why this writes durable dated objects rather than a data/raw parquet.
data/raw is gitignored and the Cloud Run Job's filesystem is ephemeral, so a
snapshot written there during a weekly run evaporates when the job exits. This
is closer to serving/publish.py than to ingestion/pull_pbp.py: immutable
snapshots, one per week, in the bucket the pipeline already owns.

The 168 hour retention happens to match the job's cadence exactly, so a weekly
Tuesday snapshot at lookback_hours=168 tiles the season with no gaps and no
overlap.

Phase 4b cannot be measured yet, and nothing here feeds the model. The rule is
that a feature waits for a benchmark, and the benchmark exists but the history
does not. This starts the clock.

Run from the repo root:
    python ingestion/pull_sleeper.py --out-dir build/sleeper
    python ingestion/pull_sleeper.py --bucket $ARTIFACT_BUCKET
"""
from datetime import datetime, timezone
from pathlib import Path
import argparse
import json
import sys
import urllib.request

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

API = "https://api.sleeper.app/v1/players/nfl/trending"

# The measured retention ceiling. Asking for more returns the same payload, so
# a weekly snapshot at this value covers the week exactly.
LOOKBACK_HOURS = 168

# Measured, not chosen: the endpoint returns 100 rows per kind whatever limit
# says. 150 and 500 both come back with 100, so this records the real ceiling
# rather than implying a cap that does not exist.
LIMIT = 100

KINDS = ("add", "drop")


def fetch(kind: str, lookback_hours: int = LOOKBACK_HOURS, limit: int = LIMIT) -> list:
    """
    One kind of trend. Read-only, unauthenticated, non-commercial use only,
    and well under Sleeper's 1000 requests per minute: this makes two calls a
    week.
    """
    url = f"{API}/{kind}?lookback_hours={lookback_hours}&limit={limit}"
    with urllib.request.urlopen(url, timeout=30) as response:
        return json.load(response)


def gsis_bridge() -> pl.DataFrame:
    """
    sleeper_id to gsis_id. 6,231 of 12,545 playerids rows carry both, which is
    better coverage than the fantasypros bridge the consensus baseline uses.
    """
    import nflreadpy as nfl

    ids = nfl.load_ff_playerids()
    return (
        ids.filter(pl.col("sleeper_id").is_not_null() & pl.col("gsis_id").is_not_null())
        .select(
            pl.col("sleeper_id").cast(pl.Utf8),
            pl.col("gsis_id").cast(pl.Utf8).alias("player_id"),
        )
        .unique(subset=["sleeper_id"])
    )


def snapshot(season: int, week: int) -> pl.DataFrame:
    """
    Both kinds, bridged to gsis, stamped so the row is self describing.

    fetched_at and lookback_hours are stored rather than implied. A snapshot
    that cannot be reproduced has to carry its own provenance, because there is
    no way to go back and ask what window it covered.
    """
    fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    frames = []
    for kind in KINDS:
        rows = fetch(kind)
        if not rows:
            continue
        frames.append(
            pl.DataFrame(rows).select(
                pl.col("player_id").cast(pl.Utf8).alias("sleeper_id"),
                pl.col("count").cast(pl.Int64),
                pl.lit(kind).alias("kind"),
            )
        )
    if not frames:
        raise RuntimeError("Sleeper returned no trending rows for either kind")

    trending = pl.concat(frames).join(gsis_bridge(), on="sleeper_id", how="left")

    # Sleeper trends team defenses alongside players, keyed by team
    # abbreviation rather than a numeric id, so "WAS" and "BAL" appear and
    # cannot bridge to a gsis id because they are not players. Flagged rather
    # than dropped: they are out of scope for a QB/RB/WR/TE mart but are real
    # sentiment data, and a later DST phase would want them.
    trending = trending.with_columns(
        (~pl.col("sleeper_id").str.contains(r"^\d+$")).alias("is_team")
    )
    return trending.with_columns(
        pl.lit(season).cast(pl.Int32).alias("season"),
        pl.lit(week).cast(pl.Int32).alias("week"),
        pl.lit(fetched_at).alias("fetched_at"),
        pl.lit(LOOKBACK_HOURS).cast(pl.Int32).alias("lookback_hours"),
    )


def object_name(season: int, week: int) -> str:
    """One object per week, so a re-run inside the same week replaces it."""
    return f"sleeper/{season}-w{week:02d}.parquet"


def write_snapshot(
    frame: pl.DataFrame, season: int, week: int,
    out_dir: Path | None, bucket: str | None,
) -> list[str]:
    written = []
    name = object_name(season, week)

    if out_dir:
        path = out_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(path, compression="snappy")
        written.append(str(path))

    if bucket:
        from google.cloud import storage

        local = Path("/tmp") / Path(name).name
        frame.write_parquet(local, compression="snappy")
        blob = storage.Client().bucket(bucket).blob(name)
        blob.upload_from_filename(local)
        local.unlink(missing_ok=True)
        written.append(f"gs://{bucket}/{name}")

    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--season", type=int)
    parser.add_argument("--week", type=int,
                        help="The week this snapshot covers, normally the "
                             "completed week the pipeline just processed. "
                             "Omit both this and --season to resolve them "
                             "from --serving-db.")
    parser.add_argument("--serving-db", type=Path,
                        help="Resolve season and week from this DuckDB file "
                             "instead of passing them.")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--bucket", help="Defaults to nothing; pass one to persist.")
    args = parser.parse_args()

    if not args.out_dir and not args.bucket:
        parser.error("nothing to do: pass --out-dir, --bucket, or both")

    season, week = args.season, args.week
    if season is None or week is None:
        if not args.serving_db:
            parser.error("pass --season and --week, or --serving-db")
        # Imported rather than reimplemented. completed_week versus
        # upcoming_week is contract-relevant logic and there should be one
        # definition of it; the ingestion-to-serving import direction is
        # unusual but duplicating that derivation would be worse.
        import duckdb

        from serving.publish import week_context

        con = duckdb.connect(str(args.serving_db), read_only=True)
        try:
            season, completed_week, _ = week_context(con)
            week = completed_week
        finally:
            con.close()
        print(f"  resolved season {season}, completed week {week}")

    frame = snapshot(season, week)
    players = frame.filter(~pl.col("is_team"))
    matched = players.filter(pl.col("player_id").is_not_null()).height
    teams = frame.height - players.height
    # Reported against players only. Counting team defenses as bridge failures
    # understates it badly: 88% across all rows against 98.9% of actual
    # players, on the first snapshot.
    print(f"  {frame.height} trending rows: {players.height} players, "
          f"{teams} team defenses")
    print(f"  {matched} players bridged to gsis "
          f"({100 * matched / players.height:.1f}%)")
    for destination in write_snapshot(frame, season, week,
                                      args.out_dir, args.bucket):
        print(f"  wrote {destination}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
