"""Gmail API: OAuth, list/fetch messages from INBOX and SENT."""

from __future__ import annotations

import base64
import json
import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from email.utils import parseaddr
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build

logger = logging.getLogger(__name__)

try:
    from zoneinfo import ZoneInfo
except ImportError:  # pragma: no cover
    ZoneInfo = None  # type: ignore[misc, assignment]

SCOPES = [
    "https://www.googleapis.com/auth/gmail.readonly",
    "https://www.googleapis.com/auth/spreadsheets",
]

JOB_KEYWORDS = [
    "application",
    "interview",
    "recruiter",
    "thank you for applying",
    "unfortunately",
    "next steps",
    "referral",
]


@dataclass
class ParsedEmail:
    message_id: str
    thread_id: str
    internal_date_ms: int
    subject: str
    sender: str
    body_text: str
    snippet: str
    source: str  # gmail_inbox | gmail_sent
    is_reply: bool
    label_ids: list[str]


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _token_path() -> Path:
    return _project_root() / "token.json"


def _client_config_from_env(redirect_uri: str) -> dict[str, Any]:
    client_id = os.environ.get("GMAIL_CLIENT_ID", "").strip()
    client_secret = os.environ.get("GMAIL_CLIENT_SECRET", "").strip()
    if not client_id or not client_secret:
        raise RuntimeError("GMAIL_CLIENT_ID and GMAIL_CLIENT_SECRET must be set.")
    return {
        "installed": {
            "client_id": client_id,
            "client_secret": client_secret,
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
            "redirect_uris": [redirect_uri],
        }
    }


def get_credentials() -> Credentials:
    """Load or refresh OAuth credentials; run browser flow if missing."""
    redirect_uri = os.environ.get("GMAIL_REDIRECT_URI", "http://localhost:8080/").strip()
    parsed = urlparse(redirect_uri)
    port = parsed.port or 8080

    creds: Credentials | None = None
    path = _token_path()
    if path.exists():
        creds = Credentials.from_authorized_user_file(str(path), SCOPES)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            flow = InstalledAppFlow.from_client_config(
                _client_config_from_env(redirect_uri), SCOPES
            )
            creds = flow.run_local_server(
                port=port,
                open_browser=True,
                redirect_uri_trailing_slash=redirect_uri.endswith("/"),
            )
        path.write_text(creds.to_json(), encoding="utf-8")
    return creds


def build_gmail_service(creds: Credentials):
    return build("gmail", "v1", credentials=creds, cache_discovery=False)


def _decode_body(data: str | None) -> str:
    if not data:
        return ""
    try:
        return base64.urlsafe_b64decode(data.encode("utf-8")).decode("utf-8", errors="replace")
    except Exception:
        return ""


def _walk_parts(payload: dict[str, Any], bodies: list[str]) -> None:
    mime = payload.get("mimeType", "")
    body = payload.get("body", {}) or {}
    b64 = body.get("data")
    if mime == "text/plain" and b64:
        bodies.append(_decode_body(b64))
    elif mime == "text/html" and b64:
        bodies.append(_decode_body(b64))
    for part in payload.get("parts") or []:
        _walk_parts(part, bodies)


def _extract_body(payload: dict[str, Any]) -> str:
    bodies: list[str] = []
    _walk_parts(payload, bodies)
    plain = next((b for b in bodies if "<html" not in b.lower()[:200]), None)
    if plain:
        return plain.strip()
    return "\n".join(bodies).strip()


def _headers_dict(headers: list[dict[str, str]] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not headers:
        return out
    for h in headers:
        name = (h.get("name") or "").lower()
        val = h.get("value") or ""
        out[name] = val
    return out


def _trim_body(text: str, max_chars: int = 12000) -> str:
    t = " ".join(text.split())
    if len(t) <= max_chars:
        return t
    return t[: max_chars - 3] + "..."


def message_matches_keywords(subject: str, snippet: str, body: str) -> bool:
    blob = f"{subject}\n{snippet}\n{body}".lower()
    return any(kw.lower() in blob for kw in JOB_KEYWORDS)


def parse_message_resource(msg: dict[str, Any], source: str) -> ParsedEmail | None:
    mid = msg.get("id") or ""
    tid = msg.get("threadId") or ""
    internal = int(msg.get("internalDate", "0") or 0)
    payload = msg.get("payload") or {}
    hdrs = _headers_dict(payload.get("headers"))
    subject = hdrs.get("subject", "")
    from_raw = hdrs.get("from", "")
    _, sender_addr = parseaddr(from_raw)
    sender = sender_addr or from_raw
    body = _extract_body(payload)
    snippet = msg.get("snippet") or ""
    in_reply = bool(hdrs.get("in-reply-to") or hdrs.get("references"))
    labels = list(msg.get("labelIds") or [])
    return ParsedEmail(
        message_id=mid,
        thread_id=tid,
        internal_date_ms=internal,
        subject=subject,
        sender=sender,
        body_text=_trim_body(body or snippet),
        snippet=snippet,
        source=source,
        is_reply=in_reply,
        label_ids=labels,
    )


def list_message_ids(
    service,
    query: str,
    max_results: int = 100,
) -> list[str]:
    ids: list[str] = []
    page_token: str | None = None
    while len(ids) < max_results:
        remaining = max_results - len(ids)
        batch = min(remaining, 100)
        req = (
            service.users()
            .messages()
            .list(userId="me", q=query, maxResults=batch, pageToken=page_token)
        )
        resp = req.execute()
        for m in resp.get("messages") or []:
            if m.get("id"):
                ids.append(m["id"])
        page_token = resp.get("nextPageToken")
        if not page_token:
            break
    return ids


def fetch_full_message(service, msg_id: str) -> dict[str, Any]:
    return (
        service.users()
        .messages()
        .get(userId="me", id=msg_id, format="full")
        .execute()
    )


def jobflow_timezone():
    """IANA zone for tab names and 'yesterday' (default UTC). Set JOBFLOW_TZ e.g. America/Chicago."""
    name = os.environ.get("JOBFLOW_TZ", "UTC").strip()
    if ZoneInfo and name:
        try:
            return ZoneInfo(name)
        except Exception:
            logger.warning("Invalid JOBFLOW_TZ=%r; using UTC", name)
            return timezone.utc
    return timezone.utc


def gmail_lookback_days() -> int:
    """GMAIL_LOOKBACK_DAYS: days before today for Gmail `after:` start (1–365, default 1)."""
    raw = os.environ.get("GMAIL_LOOKBACK_DAYS", "1").strip()
    try:
        days = int(raw)
    except ValueError:
        logger.warning("Invalid GMAIL_LOOKBACK_DAYS=%r; using 1", raw)
        days = 1
    return max(1, min(days, 365))


def build_gmail_after_query() -> str:
    """
    Gmail search fragment: messages on or after a calendar start date in JOBFLOW_TZ.

    GMAIL_LOOKBACK_DAYS (default 1): how many days before *today* that start date is.
      - 1 → same as \"since yesterday\" (start = today - 1 day).
      - 7 → roughly the last week (start = today - 7 days).
    """
    tz = jobflow_timezone()
    days = gmail_lookback_days()
    start = datetime.now(tz).date() - timedelta(days=days)
    return f"after:{start.year}/{start.month:02d}/{start.day:02d}"


def build_since_yesterday_after_query() -> str:
    """Same as build_gmail_after_query() (kept for older call sites)."""
    return build_gmail_after_query()


def build_after_query(since_internal_date_ms: int | None) -> str:
    """Legacy: messages on or after a given internalDate day (UTC). Prefer build_since_yesterday_after_query."""
    if not since_internal_date_ms:
        return ""
    dt = datetime.fromtimestamp(since_internal_date_ms / 1000, tz=timezone.utc)
    return f"after:{dt.year}/{dt.month:02d}/{dt.day:02d}"


def load_state() -> dict[str, Any]:
    p = _project_root() / "jobflow_state.json"
    if not p.exists():
        return {"last_internal_date_ms": 0, "processed_message_ids": []}
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return {"last_internal_date_ms": 0, "processed_message_ids": []}


def save_state(state: dict[str, Any]) -> None:
    p = _project_root() / "jobflow_state.json"
    # cap processed id list to last 50k to avoid huge file
    ids = state.get("processed_message_ids") or []
    if len(ids) > 50_000:
        ids = ids[-50_000:]
        state = {**state, "processed_message_ids": ids}
    p.write_text(json.dumps(state, indent=2), encoding="utf-8")
