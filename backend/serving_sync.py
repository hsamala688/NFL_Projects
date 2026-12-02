"""
Keep the agent pointed at the current week's serving.duckdb.

On Cloud Run the service has no db/ directory: the weekly Job writes each run's
serving.duckdb to runs/<season>-w<week>/ in the bucket, and this module pulls
the one latest/manifest.json points at into /tmp.

Checked on request, at most every CHECK_INTERVAL seconds, never by a background
thread. The edge learned that a background loop gets no CPU on a throttled
Cloud Run instance (PLAN.md Phase 6, measured 2026-11-30), so this was designed
for refresh-on-request from the start. With min-instances=0 most requests are
cold starts anyway, which load the current run before serving.

With ARTIFACT_BUCKET unset nothing is downloaded and the agent keeps its
default db/serving.duckdb, which is how it runs locally.
"""
from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
import time
from pathlib import Path

import agent.tools as tools

logger = logging.getLogger(__name__)

CHECK_INTERVAL = 300  # seconds, the edge's refreshInterval
MANIFEST_OBJECT = "latest/manifest.json"
DB_OBJECT = "serving.duckdb"

# The only artifact_path shape publish.py writes. Anything else is refused
# rather than joined into an object name, the same stance the edge's
# runObjectPath takes toward a manifest it did not expect.
_ARTIFACT_PATH = re.compile(r"^runs/\d{4}-w\d{2}/?$")


class ServingDB:
    def __init__(self, bucket_name: str | None):
        self._bucket_name = bucket_name or None
        self._bucket = None
        self._lock = threading.Lock()
        self._last_check = 0.0
        self.artifact_path: str | None = None

    @property
    def enabled(self) -> bool:
        return self._bucket_name is not None

    @property
    def ready(self) -> bool:
        """True once a run is loaded, or always when running from a local db/."""
        return not self.enabled or self.artifact_path is not None

    def ensure_fresh(self) -> None:
        """
        Load the current run if the last check is stale. Blocking I/O, so the
        async endpoint calls it through asyncio.to_thread.

        The first load blocks every request behind it, since there is nothing
        to answer from yet. After that a request that finds a refresh already
        running answers from the run it has rather than waiting.
        """
        if not self.enabled:
            return
        if self.ready and time.monotonic() - self._last_check < CHECK_INTERVAL:
            return
        if not self._lock.acquire(blocking=not self.ready):
            return
        try:
            if self.ready and time.monotonic() - self._last_check < CHECK_INTERVAL:
                return
            self._refresh()
        except Exception:  # noqa: BLE001 - keep serving the run already loaded
            logger.exception("serving.duckdb refresh failed, keeping %s", self.artifact_path)
        finally:
            # Recorded on failure too, so a bucket outage costs one slow
            # request per interval rather than every request.
            self._last_check = time.monotonic()
            self._lock.release()

    def _refresh(self) -> None:
        if self._bucket is None:
            from google.cloud import storage

            self._bucket = storage.Client().bucket(self._bucket_name)

        manifest = json.loads(self._bucket.blob(MANIFEST_OBJECT).download_as_bytes())
        artifact_path = str(manifest.get("artifact_path", ""))
        if not _ARTIFACT_PATH.match(artifact_path):
            raise ValueError(f"unexpected artifact_path {artifact_path!r}")
        artifact_path = artifact_path.rstrip("/")
        if artifact_path == self.artifact_path:
            return

        # /tmp on Cloud Run is memory, so write beside the target and rename:
        # a request never opens a half-written file, and the old run's file is
        # deleted once nothing new will open it. An open DuckDB handle on Linux
        # keeps reading the unlinked file until it closes.
        dest = Path(tempfile.gettempdir()) / f"serving-{artifact_path.replace('/', '-')}.duckdb"
        partial = dest.with_suffix(".part")
        self._bucket.blob(f"{artifact_path}/{DB_OBJECT}").download_to_filename(str(partial))
        os.replace(partial, dest)

        previous = Path(tools._DB_PATH)
        tools._DB_PATH = dest
        self.artifact_path = artifact_path
        logger.info("serving.duckdb loaded from %s", artifact_path)

        if previous != dest and previous.parent == dest.parent:
            previous.unlink(missing_ok=True)
