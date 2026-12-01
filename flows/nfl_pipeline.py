"""
The weekly pipeline, end to end.

    pull pbp + player stats + schedules -> load views -> dbt run -> dbt test
        -> build serving db -> snapshot sentiment -> publish

Nine stages. The last two carry opposite failure policies on purpose. Publish
aborts loudly, because the projection is the headline feature and the
manifest-pointer-last ordering makes a loud failure safe: the previous
artifact keeps serving. The sentiment snapshot never fails the run, because
nothing reads it yet and an outage should cost one week of accumulating
history rather than a week of artifacts.

Build serving db and publish are the point of the flow existing. Before they
were wired in, the flow stopped at `dbt test` and the serving database the
agent actually reads was built by hand, which is why weekly automation did not
work. Scheduling was never the missing piece.

Invoked as a one shot command, not a daemon. A weekly job should not need a
process alive for seven days to learn what time it is, so the schedule lives
in Cloud Scheduler and this exits when the work is done.

    python flows/nfl_pipeline.py --seasons 2025
    python flows/nfl_pipeline.py --seasons 2025 --out-dir build/artifacts
    python flows/nfl_pipeline.py --seasons 2025 --bucket my-bucket
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

from prefect import flow, task

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ingestion.pull_pbp import current_season, default_seasons  # noqa: E402

# Resolve the repo root relative to this file so paths work
# regardless of where you invoke the script from
REPO_ROOT = Path(__file__).parent.parent
DBT_PROJECT_DIR = REPO_ROOT / "nfl_analytics"


def _run(args: list[str], cwd: Path) -> None:
    subprocess.run(args, cwd=cwd, check=True)


@task(name="Pull PBP Data")
def pull_pbp_task(seasons: list[int]):
    """Download play-by-play Parquet files for the given seasons."""
    _run(
        [sys.executable, "ingestion/pull_pbp.py", "--seasons", *[str(s) for s in seasons]],
        REPO_ROOT,
    )


@task(name="Pull Weekly Player Stats")
def pull_player_stats_task(seasons: list[int]):
    """
    Download weekly player stats Parquet files, the spine of mart_player_week.

    Sequential with the pbp pull rather than concurrent. The two are
    independent network work and would overlap happily, but Prefect would need
    .submit() and a task runner to do it, and the weekly job has no deadline
    worth that complexity. The concurrent fetcher belongs in the Go rewrite.
    """
    _run(
        [sys.executable, "ingestion/pull_player_stats.py", "--seasons", *[str(s) for s in seasons]],
        REPO_ROOT,
    )


@task(name="Pull Schedules")
def pull_schedules_task(seasons: list[int]):
    """
    Download the schedule, which the projection stage cannot do without.

    A projection targets upcoming_week, which has no mart row, so the opponent
    a player faces next week exists in no other dataset here. A fresh
    container with no data/raw would otherwise reach build_serving_db with no
    schedules view and fail there instead of at the pull.
    """
    _run(
        [sys.executable, "ingestion/pull_schedules.py", "--seasons", *[str(s) for s in seasons]],
        REPO_ROOT,
    )


@task(name="Load DuckDB Views")
def load_duckdb_task():
    """Register Parquet files as DuckDB views."""
    _run([sys.executable, "ingestion/load_duckdb.py"], REPO_ROOT)


@task(name="dbt Run")
def dbt_run_task():
    """Run all dbt models."""
    _run(["dbt", "run"], DBT_PROJECT_DIR)


@task(name="dbt Test")
def dbt_test_task():
    """Run all dbt tests."""
    _run(["dbt", "test"], DBT_PROJECT_DIR)


@task(name="Build Serving DB")
def build_serving_db_task():
    """
    Materialize the marts into db/serving.duckdb as real tables.

    The agent connects with enable_external_access=False, so the parquet
    backed views in db/nfl.duckdb are unreadable to it and real tables are
    required. This is the stage that used to be run by hand.
    """
    _run([sys.executable, "serving/build_serving_db.py"], REPO_ROOT)


@task(name="Snapshot Sleeper Sentiment")
def snapshot_sleeper_task(bucket: str | None, out_dir: str | None):
    """
    Capture this week's trending adds and drops. Never fails the run.

    Deliberately the opposite policy to the projection stage, which aborts
    loudly. Sleeper is optional enrichment: nothing downstream reads it yet and
    nothing in the payload depends on it, so an outage should cost one week of
    sentiment history rather than a week of artifacts. The projection is the
    headline feature and its absence must be loud; this is neither.

    Runs after the serving db exists, because it resolves the completed week
    from there rather than reimplementing that derivation, and because it is a
    snapshot of now rather than an input to the marts.

    Phase 4b cannot be measured yet. Sleeper's trending endpoint serves a
    window ending now and retains exactly 168 hours, so there is no history to
    backfill and a week not captured is gone. This accumulates it.
    """
    if not bucket and not out_dir:
        print("no --bucket and no --out-dir: not snapshotting sentiment")
        return
    cmd = [sys.executable, "ingestion/pull_sleeper.py",
           "--serving-db", "db/serving.duckdb"]
    if bucket:
        cmd += ["--bucket", bucket]
    if out_dir:
        cmd += ["--out-dir", out_dir]
    try:
        _run(cmd, REPO_ROOT)
    except subprocess.CalledProcessError as error:
        print(f"sentiment snapshot failed, continuing: {error}")


@task(name="Publish Artifacts")
def publish_task(bucket: str | None, out_dir: str | None):
    """
    Write stats.json and then latest/manifest.json, pointer last.

    Skipped when there is nowhere to publish, so a local run of the flow
    still exercises every stage above it.
    """
    if not bucket and not out_dir:
        print("no --bucket and no --out-dir: nothing to publish")
        return
    cmd = [sys.executable, "serving/publish.py"]
    if bucket:
        cmd += ["--bucket", bucket]
    if out_dir:
        cmd += ["--out-dir", out_dir]
    _run(cmd, REPO_ROOT)


@flow(name="NFL Pipeline")
def nfl_pipeline(
    seasons: list[int] | None = None,
    bucket: str | None = None,
    out_dir: str | None = None,
):
    seasons = seasons or default_seasons()
    pull_pbp_task(seasons)
    pull_player_stats_task(seasons)
    pull_schedules_task(seasons)
    load_duckdb_task()
    dbt_run_task()
    dbt_test_task()
    build_serving_db_task()
    snapshot_sleeper_task(bucket, out_dir)
    publish_task(bucket, out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=default_seasons(),
        help=(
            "Seasons to pull. Defaults to every season the marts cover, "
            f"{default_seasons()[0]} through {current_season()}, recomputed "
            "per run so no code changes each September."
        ),
    )
    parser.add_argument(
        "--bucket",
        default=os.environ.get("ARTIFACT_BUCKET"),
        help="Cloud Storage bucket to publish into. Defaults to $ARTIFACT_BUCKET.",
    )
    parser.add_argument(
        "--out-dir",
        help="Also write the artifacts to this local directory.",
    )
    args = parser.parse_args()
    nfl_pipeline(seasons=args.seasons, bucket=args.bucket, out_dir=args.out_dir)
