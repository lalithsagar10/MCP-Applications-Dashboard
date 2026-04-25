"""Pipeline: Gmail → keyword filter → Gemini (batched) → Sheets; dedupe + state."""

from __future__ import annotations

import logging
from typing import Any

from google.oauth2.credentials import Credentials

from src import gemini_client, gmail_client, sheets_client

logger = logging.getLogger(__name__)


def run_pipeline(creds: Credentials) -> dict[str, Any]:
    gmail = gmail_client.build_gmail_service(creds)
    sh = sheets_client.build_sheets_service(creds)

    state = gmail_client.load_state()
    last_ms = int(state.get("last_internal_date_ms") or 0)
    processed: set[str] = set(state.get("processed_message_ids") or [])

    # Only list mail from GMAIL_LOOKBACK_DAYS (default: since yesterday) in JOBFLOW_TZ.
    after_q = gmail_client.build_gmail_after_query()
    inbox_q = f"in:inbox {after_q}"
    sent_q = f"in:sent {after_q}"

    inbox_ids = gmail_client.list_message_ids(gmail, inbox_q, max_results=200)
    sent_ids = gmail_client.list_message_ids(gmail, sent_q, max_results=200)
    to_fetch: list[tuple[str, str]] = []
    seen: set[str] = set()
    for mid in inbox_ids:
        if mid not in seen:
            to_fetch.append((mid, "gmail_inbox"))
            seen.add(mid)
    for mid in sent_ids:
        if mid not in seen:
            to_fetch.append((mid, "gmail_sent"))
            seen.add(mid)

    stats: dict[str, Any] = {
        "gmail_after": after_q,
        "gmail_lookback_days": gmail_client.gmail_lookback_days(),
        "fetched": len(to_fetch),
        "keyword_skipped": 0,
        "already_processed": 0,
        "gemini_errors": 0,
        "gemini_batch_calls": 0,
        "gemini_sent_heuristic_skip": 0,
        "gemini_emails_via_llm": 0,
        "rows_inserted": 0,
        "rows_updated": 0,
        "gemini_low_confidence_rows": 0,
        "max_internal_date_ms": last_ms,
        "sheet_tabs": [],
    }

    # (ParsedEmail, source) in Gmail walk order — Gemini batches later.
    work: list[tuple[gmail_client.ParsedEmail, str]] = []

    total_fetch = len(to_fetch)
    for n, (msg_id, source) in enumerate(to_fetch, start=1):
        if total_fetch and (n == 1 or n % 5 == 0 or n == total_fetch):
            logger.info("Gmail: examining message %s / %s", n, total_fetch)
        if msg_id in processed:
            stats["already_processed"] += 1
            continue

        raw = gmail_client.fetch_full_message(gmail, msg_id)
        parsed = gmail_client.parse_message_resource(raw, source)
        if not parsed:
            processed.add(msg_id)
            continue

        stats["max_internal_date_ms"] = max(
            stats["max_internal_date_ms"], parsed.internal_date_ms
        )

        if not gmail_client.message_matches_keywords(
            parsed.subject, parsed.snippet, parsed.body_text
        ):
            stats["keyword_skipped"] += 1
            processed.add(msg_id)
            continue

        work.append((parsed, source))

    # Classify: Sent can skip LLM; Inbox batched (few API calls).
    results_by_id: dict[str, gemini_client.EmailParseResult] = {}
    llm_queue: list[tuple[gmail_client.ParsedEmail, str]] = []

    for p, src in work:
        if gemini_client.skip_llm_for_sent_mail() and src == "gmail_sent":
            results_by_id[p.message_id] = gemini_client.heuristic_sent_row(src)
            stats["gemini_sent_heuristic_skip"] += 1
        else:
            llm_queue.append((p, src))

    bs = gemini_client.gemini_batch_size()
    for i in range(0, len(llm_queue), bs):
        chunk = llm_queue[i : i + bs]
        stats["gemini_batch_calls"] += 1
        try:
            outs = gemini_client.parse_email_batch(chunk)
        except Exception as e:
            logger.exception("Gemini batch unexpected failure: %s", e)
            stats["gemini_errors"] += 1
            for p, src in chunk:
                results_by_id[p.message_id] = gemini_client.heuristic_fallback(
                    src, src == "gmail_sent"
                )
            continue
        if len(outs) != len(chunk):
            logger.error(
                "Gemini batch returned %s rows for %s emails; using heuristics for chunk",
                len(outs),
                len(chunk),
            )
            for p, src in chunk:
                results_by_id[p.message_id] = gemini_client.heuristic_fallback(
                    src, src == "gmail_sent"
                )
            continue
        stats["gemini_emails_via_llm"] += len(chunk)
        for (p, src), gr in zip(chunk, outs):
            results_by_id[p.message_id] = gr
        gemini_client.pause_between_batch_calls()

    pending: list[tuple[gmail_client.ParsedEmail, gemini_client.EmailParseResult]] = []
    for p, src in work:
        pending.append((p, results_by_id[p.message_id]))

    pending.sort(key=lambda t: t[0].internal_date_ms)

    tabs_ensured: set[str] = set()

    total_pending = len(pending)
    for pn, (parsed, gem_res) in enumerate(pending, start=1):
        if total_pending and (pn == 1 or pn % 3 == 0 or pn == total_pending):
            logger.info("Sheets: writing row %s / %s (tab by email date)", pn, total_pending)
        tab = sheets_client.tab_title_for_internal_ms(parsed.internal_date_ms)
        if tab not in tabs_ensured:
            sheets_client.ensure_tab(sh, tab)
            tabs_ensured.add(tab)

        email_row_map = sheets_client.read_email_id_column(sh, tab)
        thread_row_map = sheets_client.read_thread_id_column(sh, tab)
        action, _ = sheets_client.upsert_job_row(
            sh,
            tab=tab,
            email_id=parsed.message_id,
            thread_id=parsed.thread_id,
            company=gem_res.company,
            role=gem_res.role,
            person=gem_res.person,
            type_=gem_res.email_type,
            status=gem_res.status,
            source=gem_res.source,
            confidence=float(gem_res.confidence),
            email_row_map=email_row_map,
            thread_row_map=thread_row_map,
        )
        if action == "insert":
            stats["rows_inserted"] += 1
        else:
            stats["rows_updated"] += 1
        if float(gem_res.confidence) == 0.0:
            stats["gemini_low_confidence_rows"] += 1

        processed.add(parsed.message_id)

    stats["sheet_tabs"] = sorted(tabs_ensured)
    stats["sheet_writes"] = stats["rows_inserted"] + stats["rows_updated"]

    state_out = {
        "last_internal_date_ms": stats["max_internal_date_ms"] or last_ms,
        "processed_message_ids": list(processed),
    }
    gmail_client.save_state(state_out)
    return stats


def configure_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
