"""Google Sheets: one tab per email calendar day; upsert by Email ID / Thread ID."""

from __future__ import annotations

import logging
import os
from datetime import datetime, timezone
from typing import Any

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build

from src.gmail_client import jobflow_timezone

logger = logging.getLogger(__name__)

HEADERS = [
    "Email ID",
    "Company",
    "Role",
    "Person",
    "Type",
    "Status",
    "Source",
    "Date",
    "Confidence",
    "Thread ID",
]


def _sheet_id() -> str:
    sid = os.environ.get("GOOGLE_SHEETS_ID", "").strip()
    if not sid:
        raise RuntimeError("GOOGLE_SHEETS_ID must be set.")
    return sid


def build_sheets_service(creds: Credentials):
    return build("sheets", "v4", credentials=creds, cache_discovery=False)


def tab_title_for_internal_ms(internal_date_ms: int) -> str:
    """Human tab name like 'April 24, 2026' in JOBFLOW_TZ."""
    tz = jobflow_timezone()
    dt = datetime.fromtimestamp(internal_date_ms / 1000, tz=tz)
    return f"{dt.strftime('%B')} {dt.day}, {dt.year}"


def _quoted_tab(title: str) -> str:
    safe = title.replace("'", "''")
    return f"'{safe}'"


def _a1(title: str, cell_range: str) -> str:
    return f"{_quoted_tab(title)}!{cell_range}"


def _existing_titles(service) -> set[str]:
    sid = _sheet_id()
    meta = (
        service.spreadsheets()
        .get(spreadsheetId=sid, fields="sheets.properties.title")
        .execute()
    )
    return {s["properties"]["title"] for s in meta.get("sheets", [])}


def ensure_tab(service, title: str) -> str:
    """
    Ensure a tab exists (max 100 chars). Write header row if missing or wrong.
    Returns the actual tab title used.
    """
    sid = _sheet_id()
    name = title[:100] if len(title) > 100 else title
    titles = _existing_titles(service)
    if name not in titles:
        service.spreadsheets().batchUpdate(
            spreadsheetId=sid,
            body={"requests": [{"addSheet": {"properties": {"title": name}}}]},
        ).execute()
    _ensure_headers_on_tab(service, name)
    return name


def _ensure_headers_on_tab(service, tab: str) -> None:
    sid = _sheet_id()
    rng = _a1(tab, "A1:J1")
    existing = (
        service.spreadsheets()
        .values()
        .get(spreadsheetId=sid, range=rng)
        .execute()
        .get("values")
    )
    if existing and len(existing[0]) >= len(HEADERS) and existing[0][: len(HEADERS)] == HEADERS:
        return
    service.spreadsheets().values().update(
        spreadsheetId=sid,
        range=rng,
        valueInputOption="RAW",
        body={"values": [HEADERS]},
    ).execute()


def read_email_id_column(service, tab: str) -> dict[str, int]:
    sid = _sheet_id()
    result = (
        service.spreadsheets()
        .values()
        .get(spreadsheetId=sid, range=_a1(tab, "A:A"))
        .execute()
    )
    rows = result.get("values") or []
    mapping: dict[str, int] = {}
    for i, row in enumerate(rows, start=1):
        if i == 1:
            continue
        if row and row[0]:
            mapping[str(row[0])] = i
    return mapping


def read_thread_id_column(service, tab: str) -> dict[str, int]:
    sid = _sheet_id()
    result = (
        service.spreadsheets()
        .values()
        .get(spreadsheetId=sid, range=_a1(tab, "J:J"))
        .execute()
    )
    rows = result.get("values") or []
    mapping: dict[str, int] = {}
    for i, row in enumerate(rows, start=1):
        if i == 1:
            continue
        if row and row[0]:
            tid = str(row[0])
            if tid not in mapping:
                mapping[tid] = i
    return mapping


def append_row(service, tab: str, row: list[Any]) -> None:
    sid = _sheet_id()
    service.spreadsheets().values().append(
        spreadsheetId=sid,
        range=_a1(tab, "A1"),
        valueInputOption="USER_ENTERED",
        insertDataOption="INSERT_ROWS",
        body={"values": [row]},
    ).execute()


def update_row(service, tab: str, row_index: int, row: list[Any]) -> None:
    sid = _sheet_id()
    rng = _a1(tab, f"A{row_index}:J{row_index}")
    service.spreadsheets().values().update(
        spreadsheetId=sid,
        range=rng,
        valueInputOption="USER_ENTERED",
        body={"values": [row]},
    ).execute()


def upsert_job_row(
    service,
    *,
    tab: str,
    email_id: str,
    thread_id: str,
    company: str,
    role: str,
    person: str,
    type_: str,
    status: str,
    source: str,
    confidence: float,
    email_row_map: dict[str, int],
    thread_row_map: dict[str, int],
) -> tuple[str, int | None]:
    date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    row = [
        email_id,
        company,
        role,
        person,
        type_,
        status,
        source,
        date_str,
        confidence,
        thread_id,
    ]

    if email_id in email_row_map:
        idx = email_row_map[email_id]
        update_row(service, tab, idx, row)
        return "update", idx

    if thread_id and thread_id in thread_row_map:
        idx = thread_row_map[thread_id]
        update_row(service, tab, idx, row)
        return "update", idx

    append_row(service, tab, row)
    return "insert", None
