# The weekly pipeline, as a Cloud Run Job.
#
# Two stages so the runtime image carries the installed packages but not pip,
# its cache, or the wheels it unpacked. The portfolio repo's Dockerfile splits
# the same way for the same reason.

# ── build ─────────────────────────────────────────────────────────────────────
FROM python:3.12-slim AS build

# requirements-pipeline.txt rather than requirements.txt: the job never imports
# streamlit, fastapi, plotly, matplotlib, google-adk or sqlglot, and leaving
# them out takes site-packages from about 1.2 GB to 826 MB.
#
# Every pin in it has a manylinux wheel for cp312, so no compiler is needed
# here. If that stops being true the build fails loudly rather than silently
# falling back to a source build.
ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copied alone so editing a .py file does not reinstall 21 packages.
COPY requirements-pipeline.txt ./
RUN pip install -r requirements-pipeline.txt

# ── runtime ───────────────────────────────────────────────────────────────────
FROM python:3.12-slim

# libgomp1 is xgboost's OpenMP runtime. It is absent from -slim and xgboost
# fails at IMPORT time without it, so the job would die before pulling a single
# play rather than at prediction time.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=build /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# dbt resolves its profile from DBT_PROFILES_DIR. The repo ships no
# profiles.yml, so the image brings its own with the container's db path.
ENV DBT_PROFILES_DIR=/app/.dbt
COPY docker/profiles.yml /app/.dbt/profiles.yml

# Prefect writes its ephemeral state here. Left at the default it would try
# $HOME/.prefect, which is fine today but ties the run to the image's user.
ENV PREFECT_HOME=/app/.prefect

COPY ingestion/ ingestion/
COPY nfl_analytics/ nfl_analytics/
COPY serving/ serving/
COPY ml/ ml/
COPY flows/ flows/
# Since Phase 6 the same image serves the agent: publish.py pre-computes
# answers.json with it, and the nfl-agent service starts it with
#   --command=uvicorn --args=backend.main:app,--host=0.0.0.0,--port=8080
COPY agent/ agent/
COPY backend/ backend/

# agent/ and src/ are deliberately absent. Nothing the job runs imports them,
# and agent/ needs google-adk, sqlglot and python-dotenv, which this image does
# not install. Copying it in would ship code that cannot import.

# ingestion writes data/raw, dbt writes db/nfl.duckdb, build_serving_db writes
# db/serving.duckdb. All three are created by the run; they exist here so the
# first write is not also a mkdir race.
RUN mkdir -p data/raw db .prefect

# ARTIFACT_BUCKET is read by serving/publish.py, and is the same variable the
# Go edge reads, so one name configures both sides. GIT_SHA is passed at deploy
# time because this image has no .git to read it from.
ENTRYPOINT ["python", "flows/nfl_pipeline.py"]

# No CMD on purpose. The seasons default is computed at run time by
# ingestion.pull_pbp.default_seasons(), so the job follows the calendar into
# each new season without a rebuild. Pinning them here would freeze the range
# at image build time, which is exactly the bug a weekly job would hide for a
# year. Override with `--args` for a one off backfill.
