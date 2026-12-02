# NFL Analytics Pipeline

An NFL analytics platform in three layers: a data pipeline, an ML layer, and an AI agent. Play-by-play and weekly player stats flow through DuckDB and dbt, XGBoost models produce situation-adjusted CPOE rankings and weekly fantasy projections, and an ADK agent answers questions about all of it in plain English. A Cloud Run Job runs the whole thing every Tuesday and publishes artifacts the portfolio site reads, and the same image runs the agent as a private Cloud Run service the site calls for live answers.

```
nflreadpy -> Parquet -> DuckDB -> dbt -> serving.duckdb -> XGBoost -> stats.json -> Cloud Storage
                                              |
                                              +-> ADK agent -> answers.json (pre-computed each Tuesday)
                                              |             -> FastAPI: nfl-agent service, local React app
                                              +-> Streamlit dashboard
```

The original thesis: raw completion percentage misleads because QBs face different throw difficulty, and CPOE (completion percentage over expected) is the honest metric. The agent is built to notice when a question is secretly about expectation-adjusted performance and reach for the model instead of the raw stat.

---

## Tech Stack

| Layer | Tool | Why |
|---|---|---|
| Data source | `nflreadpy` | Official successor to `nfl_data_py`, Python 3.12, Polars-native |
| Raw storage | Parquet (snappy) | Columnar, fast, regenerable |
| Query engine | DuckDB | OLAP, reads Parquet natively, no server |
| Transformation | dbt | Layered models, tests, docs |
| Orchestration | Prefect, run as a one-shot CLI | Cloud Scheduler owns the schedule |
| ML | XGBoost, scikit-learn | Completion model with a logistic baseline; fantasy model |
| Agent | Google ADK, `gemini-2.5-flash-lite` | Text-to-SQL with the models exposed as tools |
| Backend / frontend | FastAPI, React + TypeScript | The agent's HTTP service, and a local web app |
| Dashboard | Streamlit, Plotly | QB analytics |

---

## Project Structure

```
NFL-Projects/
├── ingestion/        # pull_pbp, pull_player_stats, pull_schedules, pull_ecr, pull_sleeper, load_duckdb
├── nfl_analytics/    # dbt project: staging/, intermediate/, marts/, tests/
├── flows/
│   └── nfl_pipeline.py   # the weekly flow
├── serving/          # build_serving_db.py, publish.py, precompute.py
├── ml/
│   ├── train.py, predict.py   # CPOE completion model (xgb_model.json)
│   ├── backtest.py            # walk-forward harness and baselines
│   ├── fantasy_model.py       # fantasy projections
│   └── fantasy/               # saved fantasy heads + metadata.json
├── agent/            # agent.py, tools.py, semantic_layer.py, respond.py, eval/
├── backend/          # FastAPI app wrapping the agent, serving_sync.py
├── frontend/         # React + TypeScript web app
├── dashboard/app.py  # Streamlit dashboard
├── ci/               # import, backtest, projection table, agent tool and answers checks
├── db/               # nfl.duckdb, serving.duckdb (gitignored)
└── data/raw/         # Parquet (gitignored)
```

---

## Setup

```bash
git clone https://github.com/hsamala688/NFL_Projects.git
cd NFL-Projects
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp profiles.yml.example ~/.dbt/profiles.yml   # then set path to your absolute db/nfl.duckdb
```

Run the whole pipeline, the same thing the weekly job does:

```bash
python flows/nfl_pipeline.py --out-dir build/artifacts                       # local artifacts
ARTIFACT_BUCKET=nfl-artifacts-973876955634 python flows/nfl_pipeline.py      # publish to GCS
```

Or stage by stage:

```bash
python ingestion/pull_pbp.py
python ingestion/pull_player_stats.py
python ingestion/load_duckdb.py
cd nfl_analytics && dbt run && dbt test
```

Models and tools:

```bash
python ml/train.py                  # CPOE model: trains 2006-2024, holds out 2025, refits 2006-2025, saves
python ml/backtest.py               # fantasy backtest report
python ml/fantasy_model.py --save   # refit every fantasy head on all history and save to ml/fantasy/
streamlit run dashboard/app.py
```

---

## Layer 1: Data Engineering

### Ingestion and storage
`pull_pbp.py` writes one Parquet file per season. `load_duckdb.py` registers each as a DuckDB view plus a unified `pbp` view, so `db/nfl.duckdb` only holds metadata. Seasons default to 1999 through the current one, recomputed each run, so nothing needs editing in September. Pass `--seasons` for a one-off backfill.

Two floors are deliberate. Raw stats (completion %, EPA, WPA) exist from 1999. Charted features like `air_yards` and `pass_location` only exist from 2006, so that's the model floor. The `pbp` view uses `union_by_name=true` so older seasons get nulls for the missing columns instead of a schema error. `nflreadpy` normalizes team codes, so SD, STL and OAK never show up.

### dbt models

All models are views.

- **`stg_pbp`, `stg_player_stats`**: select and rename, no logic.
- **`int_qb_plays`**: regular-season pass attempts with per-play EPA, air yards, CPOE, WPA, distance buckets and the ML feature columns. One row per attempt.
- **`mart_qb_season`**: one row per QB, team and season, with the 100-attempt minimum baked in. Columns include `completion_pct`, `avg_epa`, `avg_air_yards`, `avg_cpoe` (nflfastR's built-in CPOE), `interceptions` and `total_wpa`.
- **`mart_player_week`**: one row per QB/RB/WR/TE per week from nflverse's weekly stats, unique on `(player_id, season, week)`. Carries `fpts_std`, `fpts_half_ppr` and `fpts_ppr`, so ranking by a format is a column lookup. Postseason rows are kept and marked by `season_type`. Two singular tests in `nfl_analytics/tests/` check the grain and the scoring relationship.

### The weekly flow

`flows/nfl_pipeline.py` runs nine stages:

```
pull_pbp -> pull_player_stats -> pull_schedules -> load_duckdb -> dbt_run -> dbt_test
  -> build_serving_db -> snapshot_sleeper -> publish
```

- `build_serving_db` materializes the marts into `db/serving.duckdb` as real tables. The agent connects with `enable_external_access=False`, so it can't read parquet-backed views.
- `snapshot_sleeper` saves a weekly Sleeper trending snapshot. Sleeper only keeps 168 hours of history, so this collects it for a future experiment. It never fails the run.
- `publish` computes projections, writes them to a `fantasy_projection` table in `serving.duckdb` and into `stats.json`, then has the agent answer four fixed questions into `answers.json` (`serving/precompute.py`). It uploads everything and writes `latest/manifest.json` last so a run is atomic for readers. A projection failure aborts loudly and the previous week keeps serving. The pre-compute step is the opposite: it never fails the run, and an answer with no evidence rows (a refusal) is left out.

### Deploying the weekly job

One-time setup:

```bash
gcloud services enable cloudbuild.googleapis.com
gcloud storage buckets create gs://nfl-artifacts-973876955634 --project=project-4deae3fb-b926-4774-984 --location=us-central1 --uniform-bucket-level-access --public-access-prevention
gcloud iam service-accounts create pipeline-runtime --display-name="Cloud Run Job runtime identity for the weekly NFL pipeline"

# pipeline writes the one bucket, the edge only reads it, neither can change IAM
gcloud storage buckets add-iam-policy-binding gs://nfl-artifacts-973876955634 --member=serviceAccount:pipeline-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/storage.objectAdmin
gcloud storage buckets add-iam-policy-binding gs://nfl-artifacts-973876955634 --member=serviceAccount:edge-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/storage.objectViewer

# Cloud Build runs as the Compute Engine default SA, which starts with no roles and needs both
gcloud projects add-iam-policy-binding project-4deae3fb-b926-4774-984 --member=serviceAccount:973876955634-compute@developer.gserviceaccount.com --role=roles/cloudbuild.builds.builder
gcloud projects add-iam-policy-binding project-4deae3fb-b926-4774-984 --member=serviceAccount:973876955634-compute@developer.gserviceaccount.com --role=roles/serviceusage.serviceUsageConsumer
```

Build and deploy (also how you redeploy after merging pipeline changes; redeploy `nfl-agent` from the same digest too, see [Agent service](#agent-service)):

```bash
gcloud builds submit --tag us-central1-docker.pkg.dev/project-4deae3fb-b926-4774-984/portfolio/nfl-pipeline:latest .

gcloud run jobs deploy nfl-pipeline --image us-central1-docker.pkg.dev/project-4deae3fb-b926-4774-984/portfolio/nfl-pipeline@$(gcloud artifacts docker images describe us-central1-docker.pkg.dev/project-4deae3fb-b926-4774-984/portfolio/nfl-pipeline:latest --format='value(image_summary.digest)') --region=us-central1 --service-account=pipeline-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --set-env-vars=ARTIFACT_BUCKET=nfl-artifacts-973876955634,GIT_SHA=$(git rev-parse --short HEAD) --update-secrets=GOOGLE_API_KEY=gemini-api-key:latest --memory=8Gi --cpu=2 --task-timeout=3600 --max-retries=1
```

`gemini-api-key` is the free-tier AI Studio key in Secret Manager, readable by `pipeline-runtime`. Without it the run still publishes, just with no `answers.json`.

Why it looks like this:

- **Two commands, not `gcloud run jobs deploy --source .`**: `--source` can't pick a repo and creates `cloud-run-source-deploy`, which sits outside the `portfolio` repo's cleanup policy. At ~890 MB an image, that's the one thing here that grows a bill quietly.
- **By digest, not tag**: a tag moves, so a revision built from one doesn't record which bytes it ran.
- **8Gi**: the run holds 28 seasons through dbt and XGBoost, and an OOM wastes the whole 466 MB pull. Jobs are billed only while running and this fits the free tier either way.
- **`GIT_SHA`**: the image has no `.git` to read it from.

Run it, check it, then schedule it and point the edge at the bucket:

```bash
gcloud run jobs execute nfl-pipeline --region=us-central1 --wait
gcloud storage ls -r gs://nfl-artifacts-973876955634

gcloud iam service-accounts create scheduler-invoker --display-name="Cloud Scheduler identity that triggers the weekly pipeline"
gcloud run jobs add-iam-policy-binding nfl-pipeline --region=us-central1 --member=serviceAccount:scheduler-invoker@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/run.invoker
gcloud scheduler jobs create http nfl-pipeline-weekly --location=us-central1 --schedule="0 6 * * 2" --time-zone="America/Denver" --uri="https://us-central1-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/project-4deae3fb-b926-4774-984/jobs/nfl-pipeline:run" --http-method=POST --oauth-service-account-email=scheduler-invoker@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com
gcloud run services update haydenportfolio --region=us-central1 --update-env-vars=ARTIFACT_BUCKET=nfl-artifacts-973876955634
```

---

## Layer 2: Machine Learning

### CPOE completion model
An XGBoost classifier predicts whether a pass is completed from pre-snap situation only: down, distance, field position, air yards, pass location, score differential, time remaining, shotgun, no-huddle and season. Trained on 2006-2024, held out on 2025, then refit on 2006-2025 for the saved model. Logistic regression is the baseline.

| Model | AUC |
|---|---|
| Logistic Regression | 0.670 |
| XGBoost | 0.699 |

`season` is a feature on purpose: passing has gotten easier, so a model blind to era biases CPOE against older QBs, and an era-neutrality check confirms no residual drift. Air yards is the dominant predictor. The ~0.70 ceiling matches published CPOE models; the rest is coverage, separation and execution that pre-snap data can't see.

`predict.py` applies the model per play and aggregates by QB. Two CPOE numbers exist and they're different things:
- `avg_cpoe` is nflfastR's built-in CPOE, a mart column you query.
- `model_cpoe` is this project's metric, only produced by running the saved model. Never a column.

### Fantasy model
`ml/backtest.py` is a walk-forward harness: train on everything strictly before a week, score that week, roll forward. A `PRE_KICKOFF_COLUMNS` allowlist keeps the predicted week's own box score out. Baselines are recent form (last 3 appearances) and FantasyPros consensus ECR.

`ml/fantasy_model.py` fits XGBoost on lagged nflverse features, with ECR deliberately excluded. Four heads: half-PPR points, receptions, and q10/q90 for floor and ceiling. The Tuesday job loads the saved heads from `ml/fantasy/` rather than training, and refuses an artifact whose feature list doesn't match the code. Retrain seasonally, not weekly, since the weights are committed to git.

Result (2020-2026, within-week Spearman): the model beats recent form at every position and trails consensus at every position, closing 31% (QB) to 58% (WR) of the gap.

---

## Layer 3: AI Engineering

### Analyst agent
A Google ADK agent writes validated SQL over `serving.duckdb`, guided by `agent/semantic_layer.py` (column meanings, renames, baked-in filters, what it should refuse). Four tools:

- `query_marts(sql)`: read-only SELECT over `QUERYABLE_VIEWS` (`mart_qb_season`, `int_qb_plays`, `mart_player_week`, `fantasy_projection`). Anything else is rejected. Results cap at 50 rows and say when they're truncated.
- `get_definition(term)`: reads the semantic layer.
- `rank_fantasy(position, week, scoring, season, limit)`: ranks a position for a played week (actuals) or the upcoming week (projections), and every result says which.
- `run_cpoe(filters)`: runs the saved CPOE model over a slice of plays, so the agent can answer expectation-adjusted questions.

The product judgment is tool choice. "Who's the most accurate QB" is really a CPOE question, and a naive bot answers with raw completion % and is confidently wrong. Every answer is a structured object: answer, evidence rows, tool calls, confidence, caveats. Evidence is captured from tool execution, not self-reported, so every number traces to a row.

The agent runs on the AI Studio free tier (about 20 requests a day per model, so roughly 10 questions), with `GOOGLE_API_KEY` in a gitignored root `.env` locally and in Secret Manager in the cloud. The project behind the key has no billing linked, so going over the cap gets a 429, not a bill.

### Eval
`agent/eval/` is a golden set scored on tool choice, grounding (every number in the answer appears in the evidence) and abstention. Expected values are computed from `serving.duckdb` at run time so they don't go stale.

```bash
python -m agent.eval.run_eval --truth-only           # compute expected facts, no API calls
python -m agent.eval.run_eval --runs 1 --only <ids>  # live run, results saved per case
```

The pre-change agent is tagged `phase5-baseline`.

### Agent service
`backend/main.py` is a FastAPI app: `POST /ask` runs the agent live, and `/demo/questions` and `/demo/ask` serve cached answers with no LLM calls. Locally it runs with `uvicorn backend.main:app` and the React app in `frontend/` talks to it.

In production it's the `nfl-agent` Cloud Run service, running the pipeline image with a different start command. There's no API key: it's deployed `--no-allow-unauthenticated` with `roles/run.invoker` granted only to the portfolio edge's service account, so Google checks the edge's ID token before a request reaches Python. `backend/serving_sync.py` pulls the `serving.duckdb` that `latest/manifest.json` points at into `/tmp` on cold start, and re-checks on a request at most every 5 minutes (never from a background thread, since a throttled Cloud Run instance gets no CPU between requests).

```bash
# one-time: its own identity, read-only on the bucket, and only the edge may call it
gcloud iam service-accounts create agent-runtime --display-name="nfl-agent runtime" --project=project-4deae3fb-b926-4774-984
gcloud storage buckets add-iam-policy-binding gs://nfl-artifacts-973876955634 --member=serviceAccount:agent-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/storage.objectViewer
gcloud secrets add-iam-policy-binding gemini-api-key --project=project-4deae3fb-b926-4774-984 --member=serviceAccount:agent-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/secretmanager.secretAccessor

gcloud run deploy nfl-agent --project=project-4deae3fb-b926-4774-984 --region=us-central1 \
  --image=us-central1-docker.pkg.dev/project-4deae3fb-b926-4774-984/portfolio/nfl-pipeline@sha256:<same digest as the job> \
  --service-account=agent-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com \
  --no-allow-unauthenticated --ingress=all --min-instances=0 --max-instances=1 --memory=512Mi --cpu=1 --concurrency=4 \
  --command=uvicorn --args=backend.main:app,--host=0.0.0.0,--port=8080 --port=8080 \
  --set-env-vars=ARTIFACT_BUCKET=nfl-artifacts-973876955634 --set-secrets=GOOGLE_API_KEY=gemini-api-key:latest
gcloud run services add-iam-policy-binding nfl-agent --project=project-4deae3fb-b926-4774-984 --region=us-central1 --member=serviceAccount:edge-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/run.invoker
```

One image instead of two because a second one would push Artifact Registry over its 0.5 GB free tier. Rate limits, the answer cache and the off switch all live in the portfolio's Go edge, not here.

---

## Dashboard

`streamlit run dashboard/app.py`. Two tabs: **Season Stats** (QB leaderboard, completion % vs EPA scatter, top 10 by EPA, per-QB detail) and **ML Model CPOE** (CPOE leaderboard, top and bottom 10, raw completion % vs model CPOE). It loads the saved model at startup and predicts live, so there's no stale CSV.

---

## Notes

- `db/` and `data/raw/` are gitignored and regenerable. Model weights (`ml/xgb_model.json`, `ml/fantasy/`) are committed.
- DuckDB allows one write connection per file. Close open connections before `dbt run`.
- The raw interception column is `interception` (singular); the plural is only the mart's aggregate.
