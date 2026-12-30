"""Structured JSON logging that never records questions, keys or policy text."""

import json
import logging
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from claimwise.config import get_log_file, get_log_level


LOGGER_NAME = "claimwise"
_SECRET_RE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}|(?<=key=)[^&\s]+")


class _JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
            **getattr(record, "fields", {}),
        }
        return _SECRET_RE.sub("[redacted]", json.dumps(entry, default=str))


def configure_logging() -> logging.Logger:
    """Attach handlers once, even across Streamlit reruns."""
    logger = logging.getLogger(LOGGER_NAME)
    if logger.handlers:
        return logger
    logger.setLevel(get_log_level())
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    log_file = get_log_file()
    if log_file:
        try:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
        except OSError:
            pass  # Read-only hosts still get stream logs.
    for handler in handlers:
        handler.setFormatter(_JsonFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def log_event(event: str, *, level: int = logging.INFO, **fields: object) -> None:
    logging.getLogger(LOGGER_NAME).log(level, event, extra={"fields": fields})


def new_request_id() -> str:
    return uuid.uuid4().hex[:12]