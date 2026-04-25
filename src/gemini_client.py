"""Gemini: structured JSON extraction with model fallbacks and quota-aware retries."""

from __future__ import annotations

import json
import logging
import os
import random
import re
import time
from typing import Any

from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.gmail_client import ParsedEmail

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = """You classify job-hunt emails. Output ONLY valid JSON matching the schema.
Rules:
- If source is gmail_sent, type MUST be "outreach".
- If is_reply is true (email is a reply in a thread), prefer type "reply" unless clearly interview or rejection.
- If rejection (not selected, role filled, etc.), set status to "Rejected" and type "rejection" when appropriate.
- If scheduling or interview logistics, type "interview" and status "Interview".
- Otherwise use best fit among application, outreach, reply, interview, rejection, other.
- confidence: 0.0-1.0 how sure you are.
- company, role, person, status: short strings; use "" if unknown.
"""

OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "type": {
            "type": "string",
            "enum": [
                "application",
                "outreach",
                "reply",
                "interview",
                "rejection",
                "other",
            ],
        },
        "company": {"type": "string"},
        "role": {"type": "string"},
        "person": {"type": "string"},
        "status": {"type": "string"},
        "source": {
            "type": "string",
            "enum": ["gmail_inbox", "gmail_sent"],
        },
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["type", "source", "confidence"],
}

_BATCH_ITEM_PROPERTIES: dict[str, Any] = {
    "message_id": {"type": "string"},
    **dict(OUTPUT_JSON_SCHEMA["properties"]),
}

BATCH_OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "type": "array",
    "items": {
        "type": "object",
        "properties": _BATCH_ITEM_PROPERTIES,
        "required": ["message_id", "type", "source", "confidence"],
    },
}

# Default chain after GEMINI_MODEL and GEMINI_FALLBACK_MODELS (deduped).
_DEFAULT_MODEL_FALLBACKS = [
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-flash",
]


class EmailParseResult(BaseModel):
    """Gemini JSON uses \"type\"; we normalize into `email_type`."""

    model_config = ConfigDict(extra="ignore")

    email_type: str = ""
    company: str = ""
    role: str = ""
    person: str = ""
    status: str = ""
    source: str
    confidence: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="before")
    @classmethod
    def lift_type_key(cls, data: Any) -> Any:
        if isinstance(data, dict) and "type" in data and "email_type" not in data:
            data = {**data, "email_type": data.get("type")}
        return data

    @field_validator("email_type")
    @classmethod
    def normalize_email_type(cls, v: str) -> str:
        allowed = {"application", "outreach", "reply", "interview", "rejection", "other"}
        low = (v or "other").strip().lower()
        return low if low in allowed else "other"


def _api_key() -> str:
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        raise RuntimeError("GEMINI_API_KEY must be set.")
    return key


def _primary_model() -> str:
    return os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()


def _model_candidates() -> list[str]:
    """Ordered unique models: primary, GEMINI_FALLBACK_MODELS, then defaults."""
    raw = os.environ.get("GEMINI_FALLBACK_MODELS", "").strip()
    from_env = [m.strip() for m in raw.split(",") if m.strip()]
    seen: set[str] = set()
    out: list[str] = []
    for m in [_primary_model()] + from_env + _DEFAULT_MODEL_FALLBACKS:
        if not m or m in seen:
            continue
        seen.add(m)
        out.append(m)
    return out


def _retries_per_model() -> int:
    try:
        n = int(os.environ.get("GEMINI_RETRIES_PER_MODEL", "5").strip())
    except ValueError:
        n = 5
    return max(1, min(n, 10))


def _backoff_base_seconds() -> float:
    try:
        return float(os.environ.get("GEMINI_BACKOFF_BASE_SECONDS", "15.0").strip())
    except ValueError:
        return 15.0


def _backoff_max_seconds() -> float:
    """Cap a single sleep so a run does not stall forever (default 3 min)."""
    try:
        return float(os.environ.get("GEMINI_BACKOFF_MAX_SECONDS", "180.0").strip())
    except ValueError:
        return 180.0


def _resource_exhausted_extra_seconds() -> float:
    """Extra wait on quota / RESOURCE_EXHAUSTED (default 60s)."""
    try:
        return float(os.environ.get("GEMINI_RESOURCE_EXHAUSTED_EXTRA_SECONDS", "60.0").strip())
    except ValueError:
        return 60.0


def _cooldown_between_models_seconds() -> float:
    """Pause before trying the next model after retries fail (default 20s)."""
    try:
        return float(os.environ.get("GEMINI_COOLDOWN_BETWEEN_MODELS_SECONDS", "20.0").strip())
    except ValueError:
        return 20.0


def gemini_batch_size() -> int:
    """How many job emails to classify per Gemini request (default 12; max 32)."""
    try:
        n = int(os.environ.get("GEMINI_BATCH_SIZE", "12").strip())
    except ValueError:
        n = 12
    return max(1, min(n, 32))


def _batch_body_max_chars() -> int:
    try:
        return int(os.environ.get("GEMINI_BATCH_BODY_MAX_CHARS", "3000").strip())
    except ValueError:
        return 3000


def skip_llm_for_sent_mail() -> bool:
    """If true, Sent mail uses a fixed outreach row (no LLM). Default on."""
    v = os.environ.get("GEMINI_SKIP_HEURISTIC_SENT", "1").strip().lower()
    return v not in ("0", "false", "no")


def heuristic_sent_row(source: str) -> EmailParseResult:
    """Cold outreach from Sent — no API call."""
    return EmailParseResult(
        email_type="outreach",
        company="",
        role="",
        person="",
        status="",
        source=source,
        confidence=0.45,
    )


def pause_between_batch_calls() -> None:
    """Pause after each Gemini batch (default 4s; 0 disables). Uses GEMINI_PAUSE_BETWEEN_BATCHES_SECONDS or GEMINI_PAUSE_BETWEEN_EMAILS_SECONDS."""
    raw = os.environ.get("GEMINI_PAUSE_BETWEEN_BATCHES_SECONDS", "").strip()
    if not raw:
        raw = os.environ.get("GEMINI_PAUSE_BETWEEN_EMAILS_SECONDS", "4.0").strip()
    try:
        s = float(raw)
    except ValueError:
        s = 4.0
    s = max(0.0, min(s, 120.0))
    if s > 0:
        time.sleep(s)


def pause_between_email_calls() -> None:
    """Deprecated name — pauses between batches, not per email."""
    pause_between_batch_calls()


def _body_for_batch(p: ParsedEmail) -> str:
    mx = _batch_body_max_chars()
    t = (p.body_text or p.snippet or "").strip()
    t = " ".join(t.split())
    if len(t) <= mx:
        return t
    return t[: max(0, mx - 3)] + "..."


BATCH_SYSTEM_SUFFIX = (
    "\nYou receive a JSON array of emails. Respond with a JSON array of the SAME length "
    "and the SAME order. Each object must include the exact message_id from the input, "
    "plus: type, company, role, person, status, source, confidence."
)


def _retry_delay_seconds(attempt: int, exc: BaseException) -> float:
    base = _backoff_base_seconds()
    cap = _backoff_max_seconds()
    blob = _api_error_status_message(exc)
    exhausted = (
        "resource_exhausted" in blob
        or "quota" in blob
        or "rate" in blob
        or "exhaust" in blob
    )
    exp = base * (2**attempt)
    if exhausted:
        exp += _resource_exhausted_extra_seconds()
    # Allow quota waits to exceed plain cap slightly, but still bounded
    delay = min(exp, cap + _resource_exhausted_extra_seconds())
    delay += random.uniform(1.0, 4.0)
    return max(5.0, delay)


def _api_error_http_code(exc: BaseException) -> int:
    if isinstance(exc, genai_errors.APIError):
        code = getattr(exc, "code", None)
        if isinstance(code, int):
            return code
    return 0


def _api_error_status_message(exc: BaseException) -> str:
    if isinstance(exc, genai_errors.APIError):
        parts = [
            str(getattr(exc, "status", None) or ""),
            str(getattr(exc, "message", None) or ""),
            str(exc),
        ]
        return " ".join(parts).lower()
    return str(exc).lower()


def _should_retry_same_model(exc: BaseException) -> bool:
    """429 / 5xx / RESOURCE_EXHAUSTED / overloaded → backoff and retry same model."""
    code = _api_error_http_code(exc)
    if code == 429 or code >= 500:
        return True
    blob = _api_error_status_message(exc)
    if "resource_exhausted" in blob or "quota" in blob or "rate" in blob:
        return True
    if "unavailable" in blob or "overloaded" in blob or "try again" in blob:
        return True
    if isinstance(exc, genai_errors.ServerError):
        return True
    return False


def _should_skip_to_next_model(exc: BaseException) -> bool:
    """Model missing or likely not fixable by retry → try another model id."""
    code = _api_error_http_code(exc)
    if code == 404:
        return True
    blob = _api_error_status_message(exc)
    if "not found" in blob and "model" in blob:
        return True
    if code in (400, 403):
        return True
    return False


def heuristic_fallback(source: str, is_sent_folder: bool) -> EmailParseResult:
    return EmailParseResult(
        email_type="outreach" if is_sent_folder else "other",
        company="",
        role="",
        person="",
        status="",
        source=source,
        confidence=0.0,
    )


def _parse_response_text(
    text: str,
    *,
    source: str,
    is_sent_folder: bool,
) -> EmailParseResult:
    try:
        data = _extract_json(text)
    except (json.JSONDecodeError, ValueError) as e:
        logger.warning("Gemini invalid JSON output: %s", e)
        return heuristic_fallback(source, is_sent_folder)
    data.setdefault("source", source)
    if is_sent_folder:
        data["type"] = "outreach"
        data["email_type"] = "outreach"
    data["source"] = source
    try:
        return EmailParseResult.model_validate(data)
    except Exception as e:
        logger.warning("Gemini parse fallback: %s raw=%s", e, text[:500])
        return heuristic_fallback(source, is_sent_folder)


def _parse_batch_json_array(text: str) -> list[dict[str, Any]] | None:
    try:
        raw = text.strip()
        if raw.startswith("```"):
            raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
            raw = re.sub(r"\s*```$", "", raw)
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(data, list):
        return None
    out: list[dict[str, Any]] = []
    for el in data:
        if not isinstance(el, dict):
            return None
        out.append(el)
    return out


def _batch_rows_to_results(
    arr: list[dict[str, Any]],
    items: list[tuple[ParsedEmail, str]],
) -> list[EmailParseResult] | None:
    if len(arr) != len(items):
        return None
    by_id: dict[str, dict[str, Any]] = {}
    for el in arr:
        mid = el.get("message_id")
        if mid is None:
            return None
        by_id[str(mid)] = el
    out: list[EmailParseResult] = []
    for p, src in items:
        el = by_id.get(p.message_id)
        if not el:
            return None
        is_sent = src == "gmail_sent"
        try:
            row = _row_from_batch_element(el, src, is_sent)
            out.append(row)
        except Exception:
            return None
    return out


def _row_from_batch_element(el: dict[str, Any], source: str, is_sent: bool) -> EmailParseResult:
    data = {**el}
    data.setdefault("source", source)
    if is_sent:
        data["type"] = "outreach"
        data["email_type"] = "outreach"
    data["source"] = source
    if "email_type" not in data and "type" in data:
        data["email_type"] = data.get("type")
    return EmailParseResult.model_validate(data)


def _fallback_parse_each_with_llm(
    items: list[tuple[ParsedEmail, str]],
) -> list[EmailParseResult]:
    out: list[EmailParseResult] = []
    for p, src in items:
        is_sent = src == "gmail_sent"
        out.append(
            parse_email_with_gemini(
                subject=p.subject,
                sender=p.sender,
                body=_body_for_batch(p),
                source=src,
                is_reply=p.is_reply,
                is_sent_folder=is_sent,
            )
        )
    return out


def parse_email_batch(items: list[tuple[ParsedEmail, str]]) -> list[EmailParseResult]:
    """
    One Gemini request for up to gemini_batch_size() emails (far fewer API calls than per-email).
    On persistent failure, falls back to per-email calls for this chunk only.
    """
    if not items:
        return []

    client = genai.Client(api_key=_api_key())
    payload: list[dict[str, Any]] = []
    for p, src in items:
        payload.append(
            {
                "message_id": p.message_id,
                "subject": p.subject,
                "sender": p.sender,
                "body": _body_for_batch(p),
                "source": src,
                "is_reply": p.is_reply,
                "is_sent_folder": src == "gmail_sent",
            }
        )
    prompt = (
        "Classify each email for a job-search tracker. "
        "Return ONLY a JSON array, same length and order as input.\n"
        f"Input:\n{json.dumps(payload, ensure_ascii=False)}"
    )
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION + BATCH_SYSTEM_SUFFIX,
        response_mime_type="application/json",
        response_json_schema=BATCH_OUTPUT_JSON_SCHEMA,
        temperature=0.2,
    )

    candidates = _model_candidates()
    retries = _retries_per_model()
    cooldown = _cooldown_between_models_seconds()
    last_exc: BaseException | None = None

    for mi, model_id in enumerate(candidates):
        if mi > 0 and cooldown > 0:
            logger.info(
                "Gemini batch: pausing %.0fs before model %s",
                cooldown,
                model_id,
            )
            time.sleep(cooldown)
        for attempt in range(retries):
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=config,
                )
                text = (resp.text or "").strip()
                arr = _parse_batch_json_array(text)
                if not arr:
                    raise ValueError("batch JSON parse failed")
                parsed_rows = _batch_rows_to_results(arr, items)
                if parsed_rows is None:
                    raise ValueError("batch length or message_id mismatch")
                logger.info(
                    "Gemini batch OK: model=%s emails=%s",
                    model_id,
                    len(items),
                )
                return parsed_rows
            except (genai_errors.ClientError, genai_errors.ServerError) as e:
                last_exc = e
                code = _api_error_http_code(e)
                if code == 401:
                    logger.error("Gemini API key rejected (401); batch fallback per email")
                    return _fallback_parse_each_with_llm(items)
                if _should_skip_to_next_model(e):
                    logger.info(
                        "Gemini batch model %s not usable (%s); next model",
                        model_id,
                        code or e,
                    )
                    break
                if _should_retry_same_model(e) and attempt + 1 < retries:
                    delay = _retry_delay_seconds(attempt, e)
                    logger.info(
                        "Gemini batch transient (attempt %s/%s); sleep %.0fs — %s",
                        attempt + 1,
                        retries,
                        delay,
                        e,
                    )
                    time.sleep(delay)
                    continue
                logger.info(
                    "Gemini batch model %s exhausted for this round (%s); next model",
                    model_id,
                    e,
                )
                break
            except Exception as e:
                last_exc = e
                logger.info("Gemini batch error on %s: %s; next model", model_id, e)
                break

    if last_exc:
        logger.warning(
            "Gemini batch failed after all models (%s); falling back to %s per-email calls",
            last_exc,
            len(items),
        )
    return _fallback_parse_each_with_llm(items)


def parse_email_with_gemini(
    *,
    subject: str,
    sender: str,
    body: str,
    source: str,
    is_reply: bool,
    is_sent_folder: bool,
) -> EmailParseResult:
    """
    Call Gemini with primary + fallback models. Retries transient limits per model,
    then switches model. Never raises API errors — returns a low-confidence row so
    the Gmail → Sheets pipeline continues.
    """
    client = genai.Client(api_key=_api_key())
    user_payload = {
        "subject": subject,
        "sender": sender,
        "body": body,
        "source": source,
        "is_reply": is_reply,
        "is_sent_folder": is_sent_folder,
    }
    prompt = (
        "Analyze this email and return JSON with keys: "
        "type, company, role, person, status, source, confidence.\n"
        f"Context JSON:\n{json.dumps(user_payload, ensure_ascii=False)}"
    )
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        response_mime_type="application/json",
        response_json_schema=OUTPUT_JSON_SCHEMA,
        temperature=0.2,
    )

    candidates = _model_candidates()
    retries = _retries_per_model()
    cooldown = _cooldown_between_models_seconds()
    last_exc: BaseException | None = None

    for mi, model_id in enumerate(candidates):
        if mi > 0 and cooldown > 0:
            logger.info(
                "Gemini: pausing %.0fs before trying model %s",
                cooldown,
                model_id,
            )
            time.sleep(cooldown)
        for attempt in range(retries):
            try:
                resp = client.models.generate_content(
                    model=model_id,
                    contents=prompt,
                    config=config,
                )
                text = (resp.text or "").strip()
                return _parse_response_text(
                    text, source=source, is_sent_folder=is_sent_folder
                )
            except (genai_errors.ClientError, genai_errors.ServerError) as e:
                last_exc = e
                code = _api_error_http_code(e)

                if code == 401:
                    logger.error("Gemini API key rejected (401); skipping further models")
                    return heuristic_fallback(source, is_sent_folder)

                if _should_skip_to_next_model(e):
                    logger.info(
                        "Gemini model %s not usable (%s); trying next model",
                        model_id,
                        code or e,
                    )
                    break

                if _should_retry_same_model(e) and attempt + 1 < retries:
                    delay = _retry_delay_seconds(attempt, e)
                    logger.info(
                        "Gemini %s transient (attempt %s/%s); waiting %.0fs then retry — %s",
                        model_id,
                        attempt + 1,
                        retries,
                        delay,
                        e,
                    )
                    time.sleep(delay)
                    continue

                logger.info(
                    "Gemini %s giving up after this round (%s); trying next model if any",
                    model_id,
                    e,
                )
                break

            except Exception as e:
                last_exc = e
                logger.info("Gemini %s unexpected error: %s; trying next model", model_id, e)
                break

    if last_exc:
        logger.error(
            "All Gemini models exhausted (%s); using heuristic row so sync continues",
            last_exc,
        )
    return heuristic_fallback(source, is_sent_folder)


def _extract_json(text: str) -> dict[str, Any]:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return json.loads(text)
