# NFL Analytics Pipeline

A production-style NFL analytics platform spanning three disciplines: a data-engineering pipeline, a machine-learning layer, and an AI-engineering layer. Raw play-by-play data flows from ingestion through DuckDB and dbt, an XGBoost completion-probability model produces situation-adjusted CPOE rankings, and a natural-language analyst agent makes the whole thing queryable in plain English through a web app.

```
nflreadpy -> Parquet -> DuckDB -> dbt -> Prefect -> XGBoost -> ADK agent -> FastAPI + React
                                          |
                                          +-> Streamlit dashboard
```

The project carries a thesis: raw completion percentage is misleading because quarterbacks face different throw difficulty, and CPOE (completion percentage over expected) is the honest metric. Every layer exists to make that thesis usable, ending with an agent that recognizes when a question is secretly about expectation-adjusted performance and reaches for the model instead of the raw stat.

---

## The Three Layers

**Data engineering.** Ingestion, columnar storage, a query engine, a tested transformation project, and scheduled orchestration. This is the foundation everything else queries.

**Machine learning.** A gradient-boosted classifier that predicts pass completion from pre-snap situation, trained era-neutrally across 20 seasons, producing model-adjusted CPOE rankings that differ meaningfully from raw completion leaderboards.

**AI engineering.** A text-to-SQL analyst agent over the DuckDB marts, with the saved model exposed as a callable tool, served through a FastAPI backend and a React frontend.

---

## Tech Stack

| Layer | Tool | Reason |
|---|---|---|
| Languages | Python 3.12, SQL, TypeScript | Pipeline and ML in Python, transforms in SQL, frontend in TypeScript |
| Data source | `nflreadpy` | Official successor to `nfl_data_py`; Python 3.12 compatible; Polars-native |
| Raw storage | Parquet (snappy) | Columnar, fast reads, regenerable |
| Query engine | DuckDB | OLAP, reads Parquet natively, no server required |
| Transformation | dbt | Three-layer model structure, testing, auto-docs |
| Orchestration | Prefect | Scheduled weekly pipeline runs |
| ML | XGBoost, scikit-learn | Gradient-boosted completion model with a logistic baseline |
| Agent | Google ADK | Text-to-SQL analyst agent with the model exposed as a tool |
| Backend | FastAPI | Serves the agent behind a demo-mode and live-agent split |
| Frontend | React + TypeScript | Web interface for the agent |
| Dashboard | Streamlit, Plotly | Interactive QB analytics dashboard |

---

## Project Structure

```
NFL-Projects/
├── ingestion/
│   ├── pull_pbp.py          # Pull PBP data from nflverse, write Parquet
│   ├── pull_player_stats.py # Pull weekly player stats, write Parquet
│   └── load_duckdb.py       # Register Parquet files as DuckDB views
├── nfl_analytics/           # dbt project
│   └── models/
│       ├── staging/         # stg_pbp.sql, stg_player_stats.sql
│       ├── intermediate/    # int_qb_plays.sql, per-play passing metrics
│       └── marts/           # mart_qb_season.sql, mart_player_week.sql
├── flows/
│   └── nfl_pipeline.py      # Prefect orchestration flow
├── ml/
│   ├── train.py             # Feature engineering, model training, evaluation
│   ├── predict.py           # Per-play predictions, QB CPOE comparison table
│   └── calibration_plot.png # Calibration curve output from train.py
├── agent/
│   ├── semantic_layer.py    # Data dictionary the agent reads before querying
│   └── tools.py             # query_marts, get_definition, run_cpoe
├── backend/                 # FastAPI app wrapping the agent
├── frontend/                # React + TypeScript web app
├── dashboard/
│   └── app.py               # Streamlit dashboard (Season Stats + ML CPOE tabs)
├── db/
│   └── nfl.duckdb           # DuckDB file (gitignored, regenerable)
├── data/
│   └── raw/                 # Parquet files (gitignored, regenerable)
├── queries/
│   └── qb_completion.sql    # Validated Phase 2 reference query
├── profiles.yml.example     # dbt profile template
└── requirements.txt
```

---

## Setup

### 1. Clone and create virtual environment

```bash
git clone https://github.com/hsamala688/NFL_Projects.git
cd NFL-Projects
python3.12 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure dbt profile

Copy the template and edit the path to match your local setup:

```bash
cp profiles.yml.example ~/.dbt/profiles.yml
```

The profile should point to `db/nfl.duckdb` using an absolute path:

```yaml
nfl_analytics:
  outputs:
    dev:
      type: duckdb
      path: /your/path/to/NFL-Projects/db/nfl.duckdb
      threads: 4
  target: dev
```

### 3. Run the full pipeline

Either run the stages by hand:

```bash
# Pull raw data. Defaults to 1999 through the current season, where 2006 is the
# model floor, the first year charted features like air_yards exist.
python ingestion/pull_pbp.py
python ingestion/pull_player_stats.py

# Register DuckDB views
python ingestion/load_duckdb.py

# Run dbt models and tests
cd nfl_analytics && dbt run && dbt test
```

or run all seven stages through the flow, which is what the weekly job does:

```bash
python flows/nfl_pipeline.py --out-dir build/artifacts
```

### 4. Train the ML model

```bash
# Trains on 2006-2024, holds out 2025, saves xgb_model.json
python ml/train.py
```

### 5. Launch the dashboard

```bash
# From repo root, loads the saved model and runs live predictions
streamlit run dashboard/app.py
```

---

## Layer 1: Data Engineering

### Ingestion and storage
`ingestion/pull_pbp.py` pulls play-by-play data via `nflreadpy` and writes one snappy-compressed Parquet file per season. `ingestion/load_duckdb.py` registers each season as a named DuckDB view plus a unified `pbp` view that globs all seasons. DuckDB reads the Parquet files directly, so `db/nfl.duckdb` stores only metadata and the underlying data stays in regenerable Parquet.

The data spans 27 seasons (1999 to 2025), 469,122 pass attempts. Two floors are deliberate. Raw stats like completion percentage, EPA and WPA are populated from 1999 onward. Charted features like `air_yards` and `pass_location` only exist from 2006, so the model floor is 2006 and 350,024 attempts carry the complete model feature set. The unified `pbp` view uses `union_by_name=true` so the older seasons resolve the absent charted columns to null instead of failing on the schema mismatch. `nflreadpy` normalizes all team codes to current franchise identifiers, so historical codes (SD, STL, OAK) never appear.

### dbt models

**Staging (`stg_pbp`).** Selects and renames relevant columns from the raw `pbp` DuckDB view. No business logic, just cleaning.

**Intermediate (`int_qb_plays`).** Filters to regular-season passing plays, computes per-play metrics (EPA, air yards, CPOE, WPA), classifies plays into distance buckets (short, medium, long), and exposes all ML feature columns. One row per pass attempt.

**Marts (`mart_qb_season`).** Aggregates to a QB season summary with a minimum 100-attempt threshold baked in.

**Marts (`mart_player_week`).** One row per QB/RB/WR/TE per week, built from nflverse's weekly player stats rather than derived from play-by-play. Carries fantasy points in all three common scoring formats (`fpts_std`, `fpts_half_ppr`, `fpts_ppr`), which differ only by the per-reception multiplier, so ranking by a chosen format is a column lookup rather than runtime arithmetic. Regular season and postseason rows both present, distinguished by `season_type`.

| Column | Description |
|---|---|
| `passer_player_name` | QB name |
| `season` | Season year |
| `completions` | Total completions |
| `attempts` | Total attempts |
| `completion_pct` | Completion percentage |
| `avg_epa` | Average EPA per play |
| `avg_air_yards` | Average air yards per attempt |
| `avg_cpoe` | Average Completion Percentage Over Expected (nflfastR built-in) |
| `interceptions` | Total interceptions |
| `total_wpa` | Total Win Probability Added |

### Orchestration
The Prefect flow at `flows/nfl_pipeline.py` wraps the full pipeline into six tasks:

```
pull_pbp -> load_duckdb -> dbt_run -> dbt_test -> build_serving_db -> publish
```

The last two are the ones that make the pipeline produce something another
service can consume. `build_serving_db` materializes the marts into
`db/serving.duckdb` as real tables, which the agent needs because it connects
with `enable_external_access=False` and cannot read parquet backed views.
`publish` writes `stats.json` and `serving.duckdb` into Cloud Storage and then
writes `latest/manifest.json` last, so a run is atomic from the consumer's
point of view.

It runs as a one shot command. A weekly job should not need a process alive for
seven days to know what time it is, so the schedule lives in Cloud Scheduler.

```bash
# Everything, writing artifacts to a local directory
python flows/nfl_pipeline.py --out-dir build/artifacts

# Everything, publishing to Cloud Storage
ARTIFACT_BUCKET=nfl-artifacts-973876955634 python flows/nfl_pipeline.py
```

Seasons default to 1999 through the current season, recomputed per run by
`ingestion.pull_pbp.default_seasons()`, so nothing needs editing each
September. The full range is deliberate rather than cautious:
`ingestion/load_duckdb.py` registers views by globbing `data/raw`, so a run
sees exactly the seasons it pulled, and a fresh container starts with that
directory empty. Pass `--seasons` for a one off backfill.

### Deploying the weekly job

One time setup, run once per project:

```bash
gcloud services enable cloudbuild.googleapis.com
```

```bash
gcloud storage buckets create gs://nfl-artifacts-973876955634 --project=project-4deae3fb-b926-4774-984 --location=us-central1 --uniform-bucket-level-access --public-access-prevention
```

```bash
gcloud iam service-accounts create pipeline-runtime --display-name="Cloud Run Job runtime identity for the weekly NFL pipeline"
```

The pipeline gets write access to the one bucket, never project wide storage
admin. The edge gets read only. Neither can change IAM.

```bash
gcloud storage buckets add-iam-policy-binding gs://nfl-artifacts-973876955634 --member=serviceAccount:pipeline-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/storage.objectAdmin
```

```bash
gcloud storage buckets add-iam-policy-binding gs://nfl-artifacts-973876955634 --member=serviceAccount:edge-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/storage.objectViewer
```

Then build the image into the `portfolio` Artifact Registry repo. This is two
commands rather than one on purpose. `gcloud run jobs deploy --source .` has no
flag for choosing a repository: it creates and uses one called
`cloud-run-source-deploy`, which sits outside the cleanup policy that keeps 5
recent versions and deletes untagged ones after 7 days. At roughly 890 MB an
image, an ungoverned repo is the one thing here that grows a bill quietly.

```bash
gcloud builds submit --tag us-central1-docker.pkg.dev/project-4deae3fb-b926-4774-984/portfolio/nfl-pipeline:latest .
```

Deploy by digest rather than by tag. A tag is a moving pointer, so a revision
built from a tag does not record which bytes it ran.

```bash
gcloud run jobs deploy nfl-pipeline --image us-central1-docker.pkg.dev/project-4deae3fb-b926-4774-984/portfolio/nfl-pipeline@$(gcloud artifacts docker images describe us-central1-docker.pkg.dev/project-4deae3fb-b926-4774-984/portfolio/nfl-pipeline:latest --format='value(image_summary.digest)') --region=us-central1 --service-account=pipeline-runtime@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --set-env-vars=ARTIFACT_BUCKET=nfl-artifacts-973876955634,GIT_SHA=$(git rev-parse --short HEAD) --memory=8Gi --cpu=2 --task-timeout=3600 --max-retries=1
```

8Gi because the run holds 28 seasons of play by play through dbt and XGBoost,
and a run that exhausts memory wastes the whole 466 MB pull. Cloud Run bills
only while a job executes, and this workload sits inside the Jobs free tier at
either size, so the higher ceiling costs nothing. `GIT_SHA` is passed in because
the image has no `.git` to read it from.

The build runs as the Compute Engine default service account, which on a new
project holds no roles at all. It needs two, and the first does not imply the
second:

```bash
gcloud projects add-iam-policy-binding project-4deae3fb-b926-4774-984 --member=serviceAccount:973876955634-compute@developer.gserviceaccount.com --role=roles/cloudbuild.builds.builder
```

```bash
gcloud projects add-iam-policy-binding project-4deae3fb-b926-4774-984 --member=serviceAccount:973876955634-compute@developer.gserviceaccount.com --role=roles/serviceusage.serviceUsageConsumer
```

```bash
gcloud run jobs execute nfl-pipeline --region=us-central1 --wait
```

```bash
gcloud storage ls -r gs://nfl-artifacts-973876955634
```

Only once a run has produced artifacts, put it on a schedule and point the edge
at the bucket. Setting `ARTIFACT_BUCKET` on the edge before there is anything
to read is harmless but pointless, since it keeps serving its built in fixture.

```bash
gcloud iam service-accounts create scheduler-invoker --display-name="Cloud Scheduler identity that triggers the weekly pipeline"
```

```bash
gcloud run jobs add-iam-policy-binding nfl-pipeline --region=us-central1 --member=serviceAccount:scheduler-invoker@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com --role=roles/run.invoker
```

```bash
gcloud scheduler jobs create http nfl-pipeline-weekly --location=us-central1 --schedule="0 6 * * 2" --time-zone="America/Denver" --uri="https://us-central1-run.googleapis.com/apis/run.googleapis.com/v1/namespaces/project-4deae3fb-b926-4774-984/jobs/nfl-pipeline:run" --http-method=POST --oauth-service-account-email=scheduler-invoker@project-4deae3fb-b926-4774-984.iam.gserviceaccount.com
```

```bash
gcloud run services update haydenportfolio --region=us-central1 --update-env-vars=ARTIFACT_BUCKET=nfl-artifacts-973876955634
```

---

## Layer 2: Machine Learning

An XGBoost binary classifier predicts whether a given pass attempt will be completed, using only pre-snap situational features. A logistic regression model serves as the baseline to quantify what the gradient-boosted model adds.

**Features:** down, yards to go, field position, air yards, pass location (left/middle/right), score differential, time remaining, shotgun, no-huddle, and season.

**Target:** `is_complete` (0/1)

**Training data:** 2006-2024 regular-season passing plays
**Holdout:** 2025 regular season

| Model | AUC |
|---|---|
| Logistic Regression (baseline) | 0.670 |
| XGBoost | 0.699 |

### Era-neutrality
Training across 20 seasons introduces a confound: passing has gotten easier over time, so a model blind to era systematically biases CPOE against older quarterbacks. The fix is adding `season` as a feature, then running an era-neutrality check that confirms the model's CPOE has no residual drift across seasons. Air yards remains the dominant predictor, confirming that depth of target is the strongest situational driver of completion.

The roughly 0.70 AUC ceiling is consistent with published CPOE models on the same data. The remaining unpredictability reflects genuine uncertainty (coverage, separation, execution) not visible in pre-snap features.

### CPOE rankings
`predict.py` applies the saved model per-play and aggregates by QB to compute model CPOE (actual completion percentage minus model-expected), then compares the model ranking against the raw completion ranking. The gap between the two rankings is the whole point: quarterbacks on easy throw schedules rank far lower once difficulty is accounted for.

Two distinct CPOE numbers live in this project, and they are not the same thing:
- `avg_cpoe` (mart column) is nflfastR's built-in CPOE from nflverse. It is a column you query.
- `model_cpoe` is this project's metric, produced only by applying the saved XGBoost model. It is never a column.

---

## Layer 3: AI Engineering

### Analyst agent
A natural-language analyst agent (Google ADK) sits over the DuckDB marts and translates football questions into validated SQL. It reads a semantic layer (`agent/semantic_layer.py`), a data dictionary covering column meanings, the dbt renames, the baked-in filters, and the abstention boundary, before writing any query.

Three tools:
- `query_marts(sql)` executes a read-only SELECT against the whitelisted views (`mart_qb_season`, `int_qb_plays`). SELECT only; anything that is not a read is parsed out and rejected. All connections are `read_only=True`, so the agent never holds a write lock.
- `get_definition(term)` reads the semantic layer.
- `run_cpoe(filters)` is the differentiator. It applies the saved XGBoost model to a filtered slice of plays and returns the CPOE aggregation, so the agent can answer expectation-adjusted questions rather than only raw aggregates.

The product judgment lives in tool selection. A question like "who is the most accurate QB" is really about expectation-adjusted performance. A naive bot answers with the raw completion leaderboard and is confidently wrong. The agent recognizes the question is about CPOE, calls `run_cpoe`, and explains why the raw ranking would mislead. The two-CPOE distinction above is the conflation most likely to break that selection, so it is stated explicitly in both the semantic layer and the agent instruction.

Every answer returns a structured object, not loose prose: the plain-English answer, the evidence rows behind it, the tool calls that ran, a confidence, and the caveats for what the data cannot capture. Every stated number traces to a row in the evidence, which is how hallucinated stats are kept out.

### Web app
A FastAPI backend wraps the agent and a React + TypeScript frontend consumes it. The public path serves cached demo responses with no live LLM calls, while the live agent is gated behind an API key. The agent queries a sandboxed DuckDB serving database that materializes the mart views into a self-contained file with external file and network access disabled, kept as a deliberate hardening showcase.

---

## Dashboard

The Streamlit dashboard reads directly from DuckDB and renders two tabs:

**Season Stats**
- Season selector to switch between available seasons
- QB Leaderboard, a sortable table of all QBs with all metrics
- Scatter plot of completion % vs avg EPA to identify efficient QBs
- Bar chart of the top 10 QBs by avg EPA
- QB detail view to select any QB and see their full stat line, including model CPOE

**ML Model CPOE**
- CPOE leaderboard of QB rankings by model-adjusted completion % over expected
- Diverging bar chart of the top and bottom 10 QBs by model CPOE
- Scatter plot of raw completion % vs model CPOE to surface which QBs are padding stats with easy throws vs genuinely outperforming their situations

The dashboard loads the saved model at startup and runs live per-play predictions to generate each QB's model CPOE, with no stale CSV required.

---

## Notes

- `db/nfl.duckdb`, `data/raw/`, and `ml/xgb_model.json` are gitignored, and all are fully regenerable by running the bootstrap commands above
- DuckDB uses file-level locking: only one write connection can be open at a time. Close any open connections before running `dbt run`
- `mart_qb_season` is a dbt view, not a materialized table, so it recomputes on every query, which is fine at this data scale
- The raw interception column is `interception` (singular); the plural exists only as the aggregated mart column
