#!/usr/bin/env python3
"""
Run one JobFlow sync and print a short summary (Sheets inserts/updates, tabs, Gmail window).

Full logs go to logs/jobflow_YYYYMMDD_HHMMSS.log so the terminal is not flooded.
From repo root:  python scripts/jobflow_sync_report.py
  (If .venv exists, the script re-runs itself with .venv/bin/python so deps resolve.)
"""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _maybe_reexec_with_venv() -> None:
    """If repo has .venv but you ran `python` from base/conda, switch to .venv (has deps)."""
    if sys.platform == "win32":
        venv_python = ROOT / ".venv" / "Scripts" / "python.exe"
    else:
        venv_python = ROOT / ".venv" / "bin" / "python"
    if not venv_python.is_file():
        return
    try:
        if Path(sys.executable).resolve() == venv_python.resolve():
            return
    except OSError:
        return
    script = Path(__file__).resolve()
    os.execv(str(venv_python), [str(venv_python), str(script), *sys.argv[1:]])


def _setup_logging() -> Path:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")

    log_dir = ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"jobflow_{stamp}.log"

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    root = logging.getLogger()
    root.handlers.clear()
    root.setLevel(logging.DEBUG)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)
    root.addHandler(fh)

    ch = logging.StreamHandler(sys.stderr)
    ch.setLevel(logging.WARNING)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    for name in (
        "httpx",
        "httpcore",
        "google",
        "google_genai",
        "googleapiclient",
        "urllib3",
        "apscheduler",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)

    return log_path


def _print_summary(stats: dict, log_path: Path, duration_s: float) -> None:
    ins = int(stats.get("rows_inserted") or 0)
    upd = int(stats.get("rows_updated") or 0)
    writes = int(stats.get("sheet_writes") or ins + upd)
    low = int(stats.get("gemini_low_confidence_rows") or 0)
    tabs = stats.get("sheet_tabs") or []

    print()
    print("=" * 64)
    print("  JOBFLOW SYNC — SUMMARY (Sheets + Gmail)")
    print("=" * 64)
    print(f"  Finished in {duration_s:.1f}s")
    print(f"  Full log file: {log_path}")
    print()
    if writes > 0:
        print(f"  Google Sheets: {ins} new row(s), {upd} updated row(s)  (total {writes})")
    else:
        print("  Google Sheets: no rows written this run (0 inserts, 0 updates)")
    if tabs:
        print(f"  Tabs used:    {', '.join(tabs)}")
    else:
        print("  Tabs used:    (none — no job emails reached the sheet step)")
    if low > 0:
        print(
            f"  Note:         {low} row(s) have confidence 0 (likely Gemini fallback / parse issue)"
        )
    print()
    print("  Gmail window:", stats.get("gmail_after", "(n/a)"))
    print("  Lookback days:", stats.get("gmail_lookback_days", "?"))
    print(f"  Gmail messages queued:       {stats.get('fetched', 0)}")
    print(f"  Skipped (already processed): {stats.get('already_processed', 0)}")
    print(f"  Skipped (keyword filter):    {stats.get('keyword_skipped', 0)}")
    print(f"  Gemini hard failures:        {stats.get('gemini_errors', 0)}")
    print(f"  Gemini batch API calls:      {stats.get('gemini_batch_calls', 0)}")
    print(f"  Inbox emails classified (LLM): {stats.get('gemini_emails_via_llm', 0)}")
    print(f"  Sent emails (no LLM):        {stats.get('gemini_sent_heuristic_skip', 0)}")
    print("=" * 64)
    print()

    latest = ROOT / "logs" / "latest_summary.txt"
    latest.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"time_utc={datetime.now(timezone.utc).isoformat()}",
        f"log={log_path}",
        f"duration_s={duration_s:.2f}",
        f"rows_inserted={ins}",
        f"rows_updated={upd}",
        f"sheet_writes={writes}",
        f"gemini_low_confidence_rows={low}",
        f"sheet_tabs={json.dumps(tabs)}",
        f"gmail_after={stats.get('gmail_after', '')}",
        f"fetched={stats.get('fetched', 0)}",
        f"already_processed={stats.get('already_processed', 0)}",
        f"keyword_skipped={stats.get('keyword_skipped', 0)}",
        f"gemini_errors={stats.get('gemini_errors', 0)}",
        f"gemini_batch_calls={stats.get('gemini_batch_calls', 0)}",
        f"gemini_emails_via_llm={stats.get('gemini_emails_via_llm', 0)}",
        f"gemini_sent_heuristic_skip={stats.get('gemini_sent_heuristic_skip', 0)}",
    ]
    latest.write_text("\n".join(lines) + "\n", encoding="utf-8")

    hist = ROOT / "logs" / "jobflow_run_history.jsonl"
    record = {"ts": datetime.now(timezone.utc).isoformat(), **{k: stats.get(k) for k in stats}}
    record["log_file"] = str(log_path)
    with hist.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, default=str) + "\n")


def main() -> int:
    import time

    _maybe_reexec_with_venv()

    log_path = _setup_logging()
    log = logging.getLogger("jobflow_sync_report")

    t0 = time.perf_counter()
    try:
        from src import gmail_client, processor

        log = logging.getLogger("jobflow_sync_report")
        log.info("Starting JobFlow sync (credentials + pipeline)")

        creds = gmail_client.get_credentials()
        stats = processor.run_pipeline(creds)
        log.info("Pipeline finished: %s", stats)
    except ModuleNotFoundError as e:
        logging.getLogger("jobflow_sync_report").exception("Sync failed: %s", e)
        print()
        print("ERROR:", e)
        print("See log file:", log_path)
        print()
        if sys.platform == "win32":
            vpy = ROOT / ".venv" / "Scripts" / "python.exe"
            vpip = ROOT / ".venv" / "Scripts" / "pip.exe"
        else:
            vpy = ROOT / ".venv" / "bin" / "python"
            vpip = ROOT / ".venv" / "bin" / "pip"
        print("Install dependencies from the Tracking folder, e.g.:")
        if vpip.is_file():
            print(f"  {vpip} install -r requirements.txt")
        else:
            print("  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt")
        if vpy.is_file():
            print("Or run with the project interpreter:")
            print(f"  {vpy} scripts/jobflow_sync_report.py")
        print()
        return 1
    except Exception as e:
        logging.getLogger("jobflow_sync_report").exception("Sync failed: %s", e)
        print()
        print("ERROR:", e)
        print("See log file:", log_path)
        print()
        return 1

    duration = time.perf_counter() - t0
    _print_summary(stats, log_path, duration)
    logging.getLogger("jobflow_sync_report").info("Summary written; sheet_writes=%s", stats.get("sheet_writes"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
