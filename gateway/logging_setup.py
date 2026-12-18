"""Structured logging + a per-request correlation id.

  LOG_FORMAT = json (default) | text        LOG_LEVEL = INFO (default)

One JSON object per line, always carrying `request_id` (taken from the caller's X-Request-ID if it is safe, else generated;
echoed back in the response header). Prompt/answer text and tokens are NEVER logged - only routing metadata."""
from __future__ import annotations

import contextvars
import json
import logging
import re
import sys
import uuid
from datetime import datetime, timezone

from .settings import Settings

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")

_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")   # anything else could be used to forge log lines
_HANDLER_FLAG = "_gateway_handler"


def new_request_id(incoming: str | None) -> str:
    return incoming if incoming and _SAFE_ID.match(incoming) else uuid.uuid4().hex


def _base(record: logging.LogRecord) -> dict:
    return {"ts": datetime.fromtimestamp(record.created, timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname, "logger": record.name, "event": record.getMessage(),
            "request_id": request_id_var.get()}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = _base(record)
        for k, v in getattr(record, "fields", {}).items():
            d.setdefault(k, v)            # core keys can't be overwritten by a field
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, ensure_ascii=False, default=str)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = _base(record)
        extra = " ".join(f"{k}={v}" for k, v in getattr(record, "fields", {}).items())
        s = f"{d['ts']} {d['level']:<7} {d['logger']} {d['event']} request_id={d['request_id']} {extra}".rstrip()
        return s + ("\n" + self.formatException(record.exc_info) if record.exc_info else "")


def configure_logging(settings: Settings | None = None) -> None:
    """Idempotent: safe to call repeatedly (reload, tests)."""
    cfg = settings or Settings.from_env()
    log = logging.getLogger("gateway")
    for h in [h for h in log.handlers if getattr(h, _HANDLER_FLAG, False)]:
        log.removeHandler(h)
    h = logging.StreamHandler(sys.stderr)
    setattr(h, _HANDLER_FLAG, True)
    h.setFormatter(TextFormatter() if cfg.log_format == "text" else JsonFormatter())
    log.addHandler(h)
    log.setLevel(cfg.log_level)


def log_event(logger: logging.Logger, level: int, event: str, *, exc_info=False, **fields) -> None:
    logger.log(level, event, extra={"fields": fields}, exc_info=exc_info)
