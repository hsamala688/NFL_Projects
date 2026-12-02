"""Check Phase 6's pre-computed answers and the agent's serving.duckdb sync.

Run from the repo root:  python ci/check_answers.py

No model and no bucket: the agent is replaced by a function and Cloud Storage
by an in-memory fake that records the order objects were written in.

What is guarded:
- build_answers publishes what succeeded, skips a failed question, stops at a
  quota error, and returns None when there is nothing to publish
- answers.json is uploaded before latest/manifest.json, because the edge never
  re-reads a run whose pointer has not changed
- the agent service loads the run the manifest names, refuses an artifact_path
  it did not expect, and keeps the loaded run when a refresh fails
"""
import json
import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import agent.tools as tools  # noqa: E402
import backend.serving_sync as serving_sync  # noqa: E402
import serving.publish as publish  # noqa: E402
from serving.precompute import build_answers, questions  # noqa: E402

QUESTIONS = questions(2026, 13, 14)
EV = [{"tool": "rank_fantasy", "query": "q", "rows": [{"player": "x"}]}]

failures: list[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)


class QuotaError(Exception):
    code = 429


# ── build_answers ────────────────────────────────────────────────────────────

doc = build_answers(2026, 13, 14, Path("unused"), ask=lambda q: {"answer": f"A: {q}", "evidence": EV})
check(doc is not None and len(doc["answers"]) == len(QUESTIONS), "every question answered")
check(doc["schema_version"] == 1 and doc["season"] == 2026 and doc["completed_week"] == 13,
      "answers.json header matches the run")
check(doc["answers"][0]["question"] == QUESTIONS[0], "questions keep their order")

calls = []


def flaky(q):
    calls.append(q)
    if q == QUESTIONS[1]:
        raise RuntimeError("tool error")
    return {"answer": "ok", "evidence": EV}


doc = build_answers(2026, 13, 14, Path("unused"), ask=flaky)
check(len(calls) == len(QUESTIONS), "a failed question does not stop the rest")
check(doc is not None and len(doc["answers"]) == len(QUESTIONS) - 1, "a failed question is skipped")

calls.clear()


def quota_after_first(q):
    calls.append(q)
    if len(calls) > 1:
        raise QuotaError("RESOURCE_EXHAUSTED")
    return {"answer": "ok", "evidence": EV}


doc = build_answers(2026, 13, 14, Path("unused"), ask=quota_after_first)
check(len(calls) == 2, f"a quota error stops early (made {len(calls)} calls)")
check(doc is not None and len(doc["answers"]) == 1, "answers before the quota error are kept")

check(build_answers(2026, 13, 14, Path("unused"), ask=lambda q: {"answer": ""}) is None,
      "empty answers publish nothing")

# The 2026-12-01 failure: a refusal is a well-formed answer with no rows.
refusal = {"answer": "I cannot determine next week. Please specify a week.", "evidence": []}
check(build_answers(2026, 13, 14, Path("unused"), ask=lambda q: refusal) is None,
      "a refusal with no evidence rows is never published")
mixed = build_answers(2026, 13, 14, Path("unused"),
                      ask=lambda q: refusal if "running backs" in q else {"answer": "ok", "evidence": EV})
check(mixed is not None and len(mixed["answers"]) == len(QUESTIONS) - 1, "only the refusal is dropped")
# The edge rejects all of answers.json if one response is over its 64 KiB
# maxAnswerBytes, so an oversized answer must be dropped, not published.
big_rows = [{"player": "x" * 200, "n": i} for i in range(400)]
big = build_answers(2026, 13, 14, Path("unused"),
                    ask=lambda q: {"answer": "ok", "evidence": [{"tool": "t", "query": "q", "rows": big_rows}]}
                    if "wide receivers" in q else {"answer": "ok", "evidence": EV})
check(big is not None and len(big["answers"]) == len(QUESTIONS) - 1, "an answer over the edge's size cap is dropped")
# The size is measured as the edge sees it: each response's bytes inside the
# file publish.py writes.
import serving.precompute as precompute  # noqa: E402
sized = {"answer": "ok", "evidence": [{"tool": "t", "query": "q", "rows": [{"a": i} for i in range(50)]}]}
doc_text = json.dumps({"schema_version": 1, "season": 2026, "completed_week": 13,
                       "answers": [{"question": "q", "response": sized}]}, indent=2)
# The response runs from its key to just before the entry's closing brace.
raw_response = doc_text[doc_text.index('"response": ') + len('"response": '):doc_text.rindex("\n    }\n  ]")]
check(json.loads(raw_response) == sized and precompute._published_size(sized) == len(raw_response),
      "_published_size matches the response's bytes in answers.json")
check(all(any(ch.isdigit() for ch in q) for q in QUESTIONS), "every question names its season or week")
check("week 14" in QUESTIONS[1] and "week 13" in QUESTIONS[3], "projections ask the upcoming week, results the completed one")

saved_key = os.environ.pop("GOOGLE_API_KEY", None)
check(build_answers(2026, 13, 14, Path("unused")) is None, "no GOOGLE_API_KEY means no answers")
if saved_key is not None:
    os.environ["GOOGLE_API_KEY"] = saved_key


# ── a fake bucket ────────────────────────────────────────────────────────────

class FakeBlob:
    def __init__(self, bucket, name):
        self.bucket, self.name, self.cache_control = bucket, name, None

    def upload_from_string(self, data, content_type=None):
        self.bucket.objects[self.name] = data.encode() if isinstance(data, str) else data
        self.bucket.order.append(self.name)

    def upload_from_filename(self, path, content_type=None):
        self.upload_from_string(Path(path).read_bytes())

    def download_as_bytes(self):
        if self.name not in self.bucket.objects:
            raise FileNotFoundError(self.name)
        return self.bucket.objects[self.name]

    def download_to_filename(self, path):
        Path(path).write_bytes(self.download_as_bytes())


class FakeBucket:
    def __init__(self):
        self.objects, self.order = {}, []

    def blob(self, name):
        return FakeBlob(self, name)


# ── publish order ────────────────────────────────────────────────────────────

bucket = FakeBucket()


class FakeClient:
    def bucket(self, _name):
        return bucket


publish.storage.Client = FakeClient
manifest = {"artifact_path": "runs/2026-w13/", "season": 2026, "completed_week": 13}
answers = {"schema_version": 1, "season": 2026, "completed_week": 13,
           "answers": [{"question": "q", "response": {"answer": "a"}}]}
publish.publish_to_gcs("b", {"manifest": manifest}, None, answers)
check("runs/2026-w13/answers.json" in bucket.order, "answers.json is uploaded")
check(bucket.order[-1] == "latest/manifest.json", "the pointer is uploaded last")
check(bucket.order.index("runs/2026-w13/answers.json") < bucket.order.index("latest/manifest.json"),
      "answers.json lands before the pointer")

bucket.order.clear()
publish.publish_to_gcs("b", {"manifest": manifest}, None, None)
check(not any(o.endswith("answers.json") for o in bucket.order), "no answers means no answers.json")

with tempfile.TemporaryDirectory() as tmp:
    publish.write_local({"manifest": manifest}, Path(tmp), None, answers)
    written = Path(tmp) / "runs/2026-w13/answers.json"
    check(written.exists() and json.loads(written.read_text()) == answers, "write_local writes answers.json")


# ── the agent's serving.duckdb sync ──────────────────────────────────────────

original_db_path = tools._DB_PATH
with tempfile.TemporaryDirectory() as tmp:
    serving_sync.tempfile.tempdir = tmp
    try:
        bucket = FakeBucket()
        bucket.objects["latest/manifest.json"] = json.dumps({"artifact_path": "runs/2026-w12/"}).encode()
        bucket.objects["runs/2026-w12/serving.duckdb"] = b"week 12"

        db = serving_sync.ServingDB("b")
        db._bucket = bucket
        check(not db.ready, "not ready before the first load")
        db.ensure_fresh()
        check(db.ready and db.artifact_path == "runs/2026-w12", "the manifest's run is loaded")
        check(Path(tools._DB_PATH).read_bytes() == b"week 12", "tools read the downloaded file")
        first = Path(tools._DB_PATH)

        # A new run inside the interval is not picked up; after it, it is.
        bucket.objects["latest/manifest.json"] = json.dumps({"artifact_path": "runs/2026-w13/"}).encode()
        bucket.objects["runs/2026-w13/serving.duckdb"] = b"week 13"
        db.ensure_fresh()
        check(db.artifact_path == "runs/2026-w12", "no re-check inside the interval")
        db._last_check -= serving_sync.CHECK_INTERVAL
        db.ensure_fresh()
        check(db.artifact_path == "runs/2026-w13" and Path(tools._DB_PATH).read_bytes() == b"week 13",
              "the next run is loaded after the interval")
        check(not first.exists(), "the previous run's file is removed from /tmp")

        # A hostile pointer and a missing object both keep the loaded run.
        for bad in ({"artifact_path": "../../etc/"}, {"artifact_path": "runs/2026-w14/"}):
            bucket.objects["latest/manifest.json"] = json.dumps(bad).encode()
            db._last_check -= serving_sync.CHECK_INTERVAL
            db.ensure_fresh()
            check(db.artifact_path == "runs/2026-w13", f"{bad} kept the loaded run")

        check(serving_sync.ServingDB(None).ready, "no bucket means the local db/ is used")
    finally:
        serving_sync.tempfile.tempdir = None
        tools._DB_PATH = original_db_path


# ── the 2026-12-01 agent fixes ───────────────────────────────────────────────

import duckdb  # noqa: E402

from agent.respond import week_context  # noqa: E402

# run_cpoe compared a string season to 2006 outside its try and crashed the
# whole answer. Both of these return before touching the database.
check(tools.run_cpoe("1999")["status"] == "error", 'run_cpoe("1999") returns an error, not a TypeError')
check(tools.run_cpoe("abc")["status"] == "error", 'run_cpoe("abc") returns an error')

# The week line the agent gets with every question, read from serving.duckdb.
with tempfile.TemporaryDirectory() as tmp:
    db = Path(tmp) / "serving.duckdb"
    con = duckdb.connect(str(db))
    con.execute("CREATE TABLE mart_player_week (season INTEGER, week INTEGER, season_type VARCHAR)")
    con.execute("INSERT INTO mart_player_week VALUES (2025, 18, 'REG'), (2026, 11, 'REG'), (2026, 12, 'REG')")
    con.execute("CREATE TABLE fantasy_projection (season INTEGER, week INTEGER)")
    con.execute("INSERT INTO fantasy_projection VALUES (2026, 13), (2026, 13)")
    con.close()
    saved = tools._DB_PATH
    try:
        tools._DB_PATH = db
        line = week_context()
        check("season is 2026" in line and "week 12" in line and "week 13 of 2026" in line,
              f"week_context names the season, last played and upcoming week: {line!r}")
        # ab_unplayed_week, 2026-12-02: asked for points in the upcoming week,
        # the agent searched for results until the 6-call cap stopped it.
        check("Week 13 has not been played" in line and "after week 12" in line,
              f"week_context says the upcoming week has no results: {line!r}")

        # An empty query_marts result must say what the data covers, so the
        # model stops instead of rewording the query.
        empty = tools.query_marts("SELECT week FROM mart_player_week WHERE season = 2026 AND week = 13")
        note = empty.get("note", "")
        check(empty["status"] == "success" and empty["rows"] == [], f"week 13 query is empty: {empty}")
        check("through week 12 of the 2026" in note and "Week 13 of 2026 has not been played" in note
              and "instead of querying again" in note,
              f"an empty query_marts result explains the coverage: {note!r}")
        found = tools.query_marts("SELECT week FROM mart_player_week WHERE season = 2026 AND week = 12")
        check(found["rows"] and "note" not in found, f"a result with rows carries no note: {found}")
        tools._DB_PATH = Path(tmp) / "missing.duckdb"
        check(week_context() == "", "week_context is empty, not an error, without a database")
    finally:
        tools._DB_PATH = saved

# The live agent answers visitor text, so every turn must carry a model call
# cap far below ADK's default of 500, or one question could spend the free
# key's whole day.
import asyncio  # noqa: E402

import agent.respond as respond  # noqa: E402

seen_configs = []


class FakeRunner:
    def __init__(self, **_kwargs):
        class Sessions:
            async def create_session(self, **_kw):
                return type("S", (), {"id": "s"})()
        self.session_service = Sessions()

    async def run_async(self, **kwargs):
        seen_configs.append(kwargs.get("run_config"))
        return
        yield  # an async generator that produces no events


real_runner = respond.InMemoryRunner
respond.InMemoryRunner = FakeRunner
try:
    asyncio.run(respond.ask_with_usage("q"))
finally:
    respond.InMemoryRunner = real_runner
check(len(seen_configs) == 1 and seen_configs[0] is not None
      and 0 < seen_configs[0].max_llm_calls == respond.MAX_MODEL_CALLS_PER_TURN <= 10,
      "every agent turn runs with a small max_llm_calls")


if failures:
    print("FAIL")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("ok: pre-computed answers and serving.duckdb sync")
