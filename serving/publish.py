"""
Turn a finished pipeline run into the two artifacts the portfolio edge reads.

Contract, from HaydenPortfolio PLAN.md section 2:

    gs://<bucket>/runs/<season>-w<week>/stats.json   the payload
    gs://<bucket>/latest/manifest.json               the pointer, written LAST

The pointer goes last because Cloud Storage is atomic per object but not
across objects. A fresh stats.json sitting beside last week's pointer is
simply invisible, which is a safe state. A fresh pointer beside a half
written payload is a broken read. Writing the pointer last is what makes a
whole run atomic from the consumer's side.

The consumer validates more than it parses. Fields it will reject a run over:
schema_version must equal 1, artifact_path must be non-empty with no "." or
".." segments, season, completed_week and upcoming_week must all be non-zero,
and generated_at must be RFC 3339. row_counts is carried for humans; the edge
does not read it. Everything below the manifest, qb_cpoe and
fantasy_projections both, is opaque bytes to the edge, which is what lets a
column be added here without a coordinated deploy.

Run from the repo root:
    python serving/publish.py --out-dir build/artifacts
    python serving/publish.py --bucket my-bucket
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import duckdb
import xgboost as xgb
from google.cloud import storage

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.fantasy_model import CONTRACT_COLUMNS, projection_rows  # noqa: E402
from ml.predict import (  # noqa: E402
    CPOE_COLUMNS,
    MODEL_PATH,
    compute_qb_cpoe,
    prepare_features,
)
from serving.precompute import build_answers  # noqa: E402

SERVING_DB = REPO_ROOT / "db" / "serving.duckdb"

# Must equal `schemaVersion` in HaydenPortfolio server/main.go. The edge
# refuses any other value rather than rendering fields it cannot interpret,
# so bumping this without bumping that one degrades to the last good payload.
SCHEMA_VERSION = 1

# Pre-computed /api/ask answers, beside stats.json in the run directory. Its
# shape is PLAN.md section 2's "Shape of answers.json".
ANSWERS_OBJECT = "answers.json"

# Reserved by the contract, filled in Phase 4. The edge never parses this key,
# so shipping the empty shape now costs nothing and means a consumer can code
# against the real structure before a model exists.
POSITIONS = ("QB", "RB", "WR", "TE")

# Counted into the manifest for humans reading a run after the fact. The edge
# never reads this key, and its manifest struct has no field for it, so adding
# a relation here is additive and does not touch schema_version.
COUNTED_RELATIONS = ("mart_qb_season", "int_qb_plays", "mart_player_week")

# The regular season has been 18 weeks since 2021, 17 before that. int_qb_plays
# filters to season_type = 'REG', so no week above this ever appears in the
# data and no week above this can be projected.
REGULAR_SEASON_WEEKS = 18


# The projection rows also land in serving.duckdb as a table, so the agent and
# the site read one computation rather than two that can drift (PLAN.md Phase
# 5, decision D). season and week are on the table and not in stats.json,
# whose row shape is frozen: the table states which week it projects, so the
# agent reads "the upcoming week" from here instead of deriving the calendar
# a second time.
PROJECTION_TABLE = "fantasy_projection"

# Explicit types, never inferred. A DataFrame round trip can land a column as
# FLOAT, and a FLOAT reaches the agent as 21.450000762939453, which is the
# Phase 2b bug arriving by yet another road.
PROJECTION_SCHEMA = {
    "season": "INTEGER",
    "week": "INTEGER",
    "player": "VARCHAR",
    "player_id": "VARCHAR",
    "team": "VARCHAR",
    "opponent": "VARCHAR",
    "position": "VARCHAR",
    "proj_std": "DOUBLE",
    "proj_half": "DOUBLE",
    "proj_ppr": "DOUBLE",
    "rank": "INTEGER",
    "floor": "DOUBLE",
    "ceiling": "DOUBLE",
}
assert list(PROJECTION_SCHEMA)[2:] == CONTRACT_COLUMNS, (
    "fantasy_projection must carry the contract columns in contract order"
)


def write_projection_table(
    con: duckdb.DuckDBPyConnection,
    season: int,
    week: int,
    projections: dict[str, list[dict]],
) -> int:
    """
    Replace fantasy_projection with this run's rows and return how many.

    One transaction, so a failure leaves the previous table rather than an
    empty one. Rows go in as query parameters rather than through a
    DataFrame, so no type is ever inferred.
    """
    columns = ", ".join(f'"{name}" {sql_type}' for name, sql_type in PROJECTION_SCHEMA.items())
    placeholders = ", ".join("?" for _ in PROJECTION_SCHEMA)
    rows = [
        (season, week, *(row[column] for column in CONTRACT_COLUMNS))
        for position in POSITIONS
        for row in projections[position]
    ]
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(f"CREATE OR REPLACE TABLE {PROJECTION_TABLE} ({columns})")
        con.executemany(f"INSERT INTO {PROJECTION_TABLE} VALUES ({placeholders})", rows)
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return len(rows)


def git_sha() -> str:
    """
    Short SHA of the commit that produced this run, or "unknown".

    $GIT_SHA wins when set, because the container the Cloud Run Job builds has
    no .git directory: the build context excludes it, so shelling out to git
    there would make every published manifest claim "unknown" provenance. The
    deploy passes the real SHA in instead.
    """
    env_sha = os.environ.get("GIT_SHA", "").strip()
    if env_sha:
        return env_sha
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip() or "unknown"
    except (subprocess.CalledProcessError, FileNotFoundError):
        # A container built without .git is a normal way to run this, and it
        # is not worth failing a whole run over a provenance string.
        return "unknown"


def week_context(con: duckdb.DuckDBPyConnection) -> tuple[int, int, int]:
    """
    Derive (season, completed_week, upcoming_week) from the loaded data.

    completed_week is the newest week present. On the Tuesday run that is the
    week which just finished, since the flow pulls after Monday night.

    upcoming_week is the next week, clamped to the end of the regular season.
    Once week 18 has been played there is no week 19 to project, and the edge
    would not catch it: its only rule is that the field is non-zero, so a 19
    would sail through and render as "projections for week 19". The clamp
    therefore has to happen on this side.

    Through the offseason the clamp holds upcoming_week equal to
    completed_week, which reads as "week 18 is both the last completed and the
    last projectable week". Both stay non-zero, which is what the edge
    requires.

    The int() casts are deliberate. DuckDB hands back its own integer types,
    and json.dumps refuses anything that is not a Python int, so a run would
    fail at serialization rather than here.
    """
    season, completed_week = con.execute(
        """
        SELECT season, max(week)
        FROM int_qb_plays
        WHERE season = (SELECT max(season) FROM int_qb_plays)
        GROUP BY season
        """
    ).fetchone()
    upcoming_week = min(int(completed_week) + 1, REGULAR_SEASON_WEEKS)
    return int(season), int(completed_week), upcoming_week


def row_counts(con: duckdb.DuckDBPyConnection) -> dict[str, int]:
    counts = {}
    for rel in COUNTED_RELATIONS:
        counts[rel] = con.execute(f'SELECT count(*) FROM "{rel}"').fetchone()[0]
    return counts


def build_manifest(
    season: int,
    completed_week: int,
    upcoming_week: int,
    counts: dict[str, int],
    generated_at: str | None = None,
) -> dict:
    """
    The pointer object, and the copy embedded in the payload.

    artifact_path is zero padded to two digits so runs sort lexically, which
    is what makes `gsutil ls runs/` readable in week order.
    """
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": generated_at
        or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "season": season,
        "completed_week": completed_week,
        "upcoming_week": upcoming_week,
        "artifact_path": f"runs/{season}-w{completed_week:02d}/",
        "git_sha": git_sha(),
        "row_counts": counts,
    }


def qb_cpoe_rows(con: duckdb.DuckDBPyConnection, season: int) -> list[dict]:
    """Score one season's attempts and rank them, as CPOE_COLUMNS defines."""
    df = con.execute(
        """
        SELECT passer_player_id, passer_player_name, possession_team, season,
               week, down, yards_to_go, yards_from_endzone, air_yards,
               pass_location, score_differential, game_seconds_remaining,
               shotgun, no_huddle, is_complete
        FROM int_qb_plays
        WHERE season = ?
        """,
        [season],
    ).df()

    df, feature_cols = prepare_features(df)
    model = xgb.XGBClassifier()
    model.load_model(MODEL_PATH)
    # float64 because predict_proba returns float32, and float32 63.6 is
    # 63.599998474121094 once it reaches JSON.
    df["completion_prob"] = model.predict_proba(df[feature_cols])[:, 1].astype("float64")

    out = compute_qb_cpoe(df)
    assert list(out.columns) == CPOE_COLUMNS, f"CPOE shape drifted: {list(out.columns)}"
    return out.to_dict(orient="records")


def build_payload(
    con: duckdb.DuckDBPyConnection,
    season: int,
    completed_week: int,
    upcoming_week: int,
    projections: dict[str, list[dict]],
    generated_at: str | None = None,
) -> dict:
    """
    The whole stats.json, in the frozen key order.

    The manifest is embedded as well as written separately, so an archived
    runs/<...>/stats.json stays self describing once latest/manifest.json has
    moved on. The payload deliberately carries no "source" field: that is the
    edge's own record of where the bytes came from, and a payload must not be
    able to claim its own provenance.
    """
    manifest = build_manifest(
        season, completed_week, upcoming_week, row_counts(con), generated_at
    )

    # Shape drift here would reach the site rather than fail, since the edge
    # carries this key as opaque bytes and never parses it. Same reason the
    # CPOE rows are asserted below: the payload is the last place a wrong
    # shape can be caught cheaply.
    for position in POSITIONS:
        assert position in projections, f"no projections for {position}"
        for row in projections[position]:
            assert list(row) == CONTRACT_COLUMNS, (
                f"projection shape drifted for {position}: {list(row)}"
            )

    return {
        "schema_version": SCHEMA_VERSION,
        "manifest": manifest,
        "qb_cpoe": qb_cpoe_rows(con, season),
        "fantasy_projections": {pos: projections[pos] for pos in POSITIONS},
    }


def to_json(obj: dict) -> str:
    """
    Serialize an artifact, refusing NaN and Infinity.

    json.dumps writes a float NaN as the bare token NaN by default, which is
    not JSON. The edge runs json.Valid over every payload and declines one
    that fails, so a single NaN projection would publish "successfully" here
    and then be silently ignored there, week after week, while the site kept
    serving the previous run. Raising instead fails the run before the
    pointer moves, which is the loud failure the rest of this file wants.
    """
    return json.dumps(obj, indent=2, allow_nan=False) + "\n"


def write_local(
    payload: dict,
    out_dir: Path,
    serving_db: Path | None = None,
    answers: dict | None = None,
) -> tuple[Path, Path]:
    """
    Write the same two objects to a local directory, same relative layout.

    This is how a run is inspected without a bucket, and how the shape is
    checked against the consumer's fixture.
    """
    manifest = payload["manifest"]
    run_dir = out_dir / manifest["artifact_path"].strip("/")
    run_dir.mkdir(parents=True, exist_ok=True)

    stats_path = run_dir / "stats.json"
    stats_path.write_text(to_json(payload))

    if serving_db is not None:
        shutil.copyfile(serving_db, run_dir / serving_db.name)

    if answers is not None:
        (run_dir / ANSWERS_OBJECT).write_text(to_json(answers))

    pointer_dir = out_dir / "latest"
    pointer_dir.mkdir(parents=True, exist_ok=True)
    pointer_path = pointer_dir / "manifest.json"
    pointer_path.write_text(to_json(manifest))

    return stats_path, pointer_path


def publish_to_gcs(
    bucket_name: str,
    payload: dict,
    serving_db: Path | None = None,
    answers: dict | None = None,
) -> tuple[str, str]:
    """
    Upload the payload, then the pointer. Order is the whole point.

    If this process dies between the two uploads, the bucket holds a complete
    new payload that nothing points at yet, and the edge keeps serving last
    week's run. That is the failure mode worth having.
    """
    manifest = payload["manifest"]
    bucket = storage.Client().bucket(bucket_name)

    stats_object = manifest["artifact_path"].strip("/") + "/stats.json"
    blob = bucket.blob(stats_object)
    blob.cache_control = "no-store"
    blob.upload_from_string(
        to_json(payload), content_type="application/json"
    )

    # The agent pulls this at cold start (PLAN.md section 2 lists it in the run
    # directory, and section 5 sizes the pull). The edge never reads it, but it
    # belongs to the same run, so it has to land before the pointer too.
    if serving_db is not None:
        db_object = manifest["artifact_path"].strip("/") + "/" + serving_db.name
        db_blob = bucket.blob(db_object)
        db_blob.cache_control = "no-store"
        db_blob.upload_from_filename(str(serving_db), content_type="application/octet-stream")

    # Optional, and before the pointer like everything else in the run. The
    # edge loads it in the same refresh as stats.json and never re-reads a run
    # whose pointer has not changed, so an answers.json written after the
    # pointer would go unseen for the whole week.
    if answers is not None:
        answers_blob = bucket.blob(manifest["artifact_path"].strip("/") + "/" + ANSWERS_OBJECT)
        answers_blob.cache_control = "no-store"
        answers_blob.upload_from_string(
            to_json(answers), content_type="application/json"
        )

    # Only now the pointer, and never cached: the edge polls it every 5 minutes
    # and a cached copy would hide a fresh run for as long as the TTL.
    pointer = bucket.blob("latest/manifest.json")
    pointer.cache_control = "no-store"
    pointer.upload_from_string(
        to_json(manifest), content_type="application/json"
    )

    return f"gs://{bucket_name}/{stats_object}", f"gs://{bucket_name}/latest/manifest.json"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument(
        "--bucket",
        default=os.environ.get("ARTIFACT_BUCKET"),
        help="Cloud Storage bucket to publish into. Defaults to $ARTIFACT_BUCKET, "
        "which is the same variable the edge reads, so one name configures both "
        "sides. Omit both to do nothing.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        help="Also write the two objects here, in the same relative layout.",
    )
    parser.add_argument(
        "--serving-db",
        type=Path,
        default=SERVING_DB,
        help="DuckDB file to read. Defaults to db/serving.duckdb.",
    )
    args = parser.parse_args()

    if not args.bucket and not args.out_dir:
        parser.error("nothing to do: pass --bucket, --out-dir, or both")
    if not args.serving_db.exists():
        parser.error(f"{args.serving_db} does not exist: run build_serving_db first")

    # The agent reads this file with external access disabled, so read it the
    # same way here. A view that still needs a parquet path would fail now
    # rather than at request time.
    con = duckdb.connect(
        str(args.serving_db), read_only=True, config={"enable_external_access": False}
    )
    try:
        season, completed_week, upcoming_week = week_context(con)
        print(
            f"  season {season}, completed week {completed_week}, "
            f"upcoming week {upcoming_week}"
        )
        # Nothing is caught. A missing artifact, a feature list that no
        # longer matches the saved weights, or a failed projection aborts the
        # run before anything is written, and the manifest-pointer-last
        # ordering means the previous week's artifact keeps serving while
        # /api/health keeps reporting the old week. That is a visible signal;
        # publishing a week with the headline feature silently emptied is not.
        projections = projection_rows(
            season, upcoming_week, args.serving_db, con=con
        )
        payload = build_payload(
            con, season, completed_week, upcoming_week, projections
        )
    finally:
        con.close()

    # After the read-only connection closes and before anything copies or
    # uploads the file, through a connection of its own. Same rows object that
    # goes into stats.json: one computation, two outputs. Nothing is caught,
    # so a failed write aborts before the manifest pointer moves, like a
    # failed projection does.
    rw = duckdb.connect(str(args.serving_db))
    try:
        written = write_projection_table(rw, season, upcoming_week, projections)
    finally:
        rw.close()
    print(f"  {PROJECTION_TABLE}: {written} rows for week {upcoming_week}")

    # After the projection table, because rank_fantasy answers "next week"
    # questions from it, and before any upload, so answers.json lands ahead of
    # the pointer. Opposite failure policy to everything above: this is
    # optional enrichment, so it can only ever cost the week its suggestions.
    try:
        answers = build_answers(season, completed_week, upcoming_week, args.serving_db)
    except Exception as exc:  # noqa: BLE001 - never fails the run
        print(f"  pre-compute failed, publishing without answers: {exc}")
        answers = None
    print(f"  {ANSWERS_OBJECT}: {len(answers['answers']) if answers else 0} answers")

    print(f"  qb_cpoe rows: {len(payload['qb_cpoe']):,}")
    print(
        "  fantasy_projections: "
        + ", ".join(f"{pos} {len(projections[pos])}" for pos in POSITIONS)
    )

    if args.out_dir:
        stats_path, pointer_path = write_local(
            payload, args.out_dir, args.serving_db, answers
        )
        print(f"  wrote {stats_path}")
        print(f"  wrote {pointer_path}  (pointer, last)")

    if args.bucket:
        stats_uri, pointer_uri = publish_to_gcs(
            args.bucket, payload, args.serving_db, answers
        )
        print(f"  uploaded {stats_uri}")
        print(f"  uploaded {pointer_uri}  (pointer, last)")

    return 0


if __name__ == "__main__":
    sys.exit(main())
