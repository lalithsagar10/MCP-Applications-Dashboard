"""JobFlow Tracker entrypoint: FastAPI + APScheduler."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI
from google.oauth2.credentials import Credentials

from src import gmail_client, processor

load_dotenv()

logger = logging.getLogger(__name__)
_scheduler = None


def _get_creds() -> Credentials:
    return gmail_client.get_credentials()


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _scheduler
    processor.configure_logging()
    from src.scheduler import start_scheduler

    _scheduler = start_scheduler(_get_creds, lambda c: processor.run_pipeline(c))
    yield
    if _scheduler:
        _scheduler.shutdown(wait=False)


app = FastAPI(title="JobFlow Tracker", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "service": "jobflow-tracker"}


@app.post("/sync")
def sync_now():
    stats = processor.run_pipeline(_get_creds())
    return {"ok": True, "stats": stats}


if __name__ == "__main__":
    import uvicorn

    processor.configure_logging()
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    interval = float(os.environ.get("JOBSYNC_INTERVAL_MINUTES", "45"))

    from src.scheduler import start_scheduler

    start_scheduler(_get_creds, lambda c: processor.run_pipeline(c), interval_minutes=interval)
    uvicorn.run("main:app", host=host, port=port, reload=False)
