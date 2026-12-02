import asyncio
import logging
import os
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from agent.respond import ask_async, AnalystResponse
from backend import cache
from backend.config import FRONTEND_ORIGINS
from backend.schemas import AskRequest
from backend.serving_sync import ServingDB

logger = logging.getLogger(__name__)

# Who may call this service is decided by Cloud Run, not here. It is deployed
# with --no-allow-unauthenticated and roles/run.invoker granted to the edge's
# service account alone, so Google checks the caller's ID token before a
# request reaches this process. The shared X-API-Key this file used to check
# was a second, weaker copy of that rule, and a secret to rotate.
serving_db = ServingDB(os.environ.get("ARTIFACT_BUCKET"))


@asynccontextmanager
async def lifespan(_: FastAPI):
    # Load the current run before taking traffic, so a cold start's first
    # question is not the one that pays for the download.
    await asyncio.to_thread(serving_db.ensure_fresh)
    yield


app = FastAPI(title="NFL Analyst API", docs_url=None, redoc_url=None, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=FRONTEND_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


@app.post("/ask", response_model=AnalystResponse)
async def ask(request: AskRequest) -> AnalystResponse:
    await asyncio.to_thread(serving_db.ensure_fresh)
    if not serving_db.ready:
        raise HTTPException(status_code=503, detail="Data not loaded yet.")
    try:
        return await ask_async(request.question)
    except Exception as exc:
        msg = str(exc)
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code == 429 or "429" in msg or "quota" in msg.lower() or "resource_exhausted" in msg.lower():
            raise HTTPException(status_code=429, detail="Rate limit reached.")
        if code == 503 or "503" in msg or "unavailable" in msg.lower():
            raise HTTPException(status_code=503, detail="AI service temporarily unavailable.")
        logger.exception("Unhandled error in /ask")
        raise HTTPException(status_code=500, detail="An error occurred processing your question.")


@app.get("/demo/questions")
async def demo_questions() -> list[str]:
    return cache.questions()


@app.post("/demo/ask", response_model=AnalystResponse)
async def demo_ask(request: AskRequest) -> AnalystResponse:
    cached = cache.lookup(request.question)
    if cached is None:
        raise HTTPException(
            status_code=404,
            detail="Question not in demo cache. Use the live /ask endpoint.",
        )
    return AnalystResponse(**cached)
