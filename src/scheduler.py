"""APScheduler: periodic JobFlow sync."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Callable

from apscheduler.schedulers.background import BackgroundScheduler
from google.oauth2.credentials import Credentials

logger = logging.getLogger(__name__)


def start_scheduler(
    creds_factory: Callable[[], Credentials],
    job_fn: Callable[[Credentials], None],
    interval_minutes: float | None = None,
) -> BackgroundScheduler:
    minutes = interval_minutes
    if minutes is None:
        minutes = float(os.environ.get("JOBSYNC_INTERVAL_MINUTES", "45"))
    minutes = max(15.0, min(120.0, minutes))

    sched = BackgroundScheduler()

    def _wrapped():
        try:
            creds = creds_factory()
            job_fn(creds)
        except Exception:
            logger.exception("Scheduled JobFlow run failed")

    sched.add_job(
        _wrapped,
        "interval",
        minutes=minutes,
        id="jobflow_sync",
        replace_existing=True,
        next_run_time=datetime.now(timezone.utc),
        coalesce=True,
        max_instances=1,
        misfire_grace_time=120,
    )
    sched.start()
    logger.info("Scheduler started: every %s minutes", minutes)
    return sched
