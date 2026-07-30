"""Structured logging configuration."""

from __future__ import annotations

import json
import logging
from logging.handlers import TimedRotatingFileHandler
from pathlib import Path
from typing import Any

from src.config import CONFIG, PROJECT_ROOT
from src.request_context import get_trace_id

_CONFIGURED = False


class ContextFilter(logging.Filter):
    """Injects request context into every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.trace_id = get_trace_id()
        if not hasattr(record, "payload"):
            record.payload = {}
        return True


class JsonLogFormatter(logging.Formatter):
    """JSON formatter for file logs."""

    def format(self, record: logging.LogRecord) -> str:
        payload = record.payload if isinstance(record.payload, dict) else {}
        log_record: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "module": record.name,
            "trace_id": getattr(record, "trace_id", "-"),
            "message": record.getMessage(),
            "extra": payload,
        }
        if record.exc_info:
            log_record["extra"]["exception"] = self.formatException(record.exc_info)
        return json.dumps(log_record, ensure_ascii=False)


def configure_logging() -> None:
    global _CONFIGURED
    if _CONFIGURED:
        return

    log_dir = PROJECT_ROOT / CONFIG.logging.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.setLevel(getattr(logging, CONFIG.logging.level.upper(), logging.INFO))

    context_filter = ContextFilter()

    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, CONFIG.logging.level.upper(), logging.INFO))
    console_handler.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s [%(trace_id)s] %(name)s: %(message)s",
            "%Y-%m-%d %H:%M:%S",
        )
    )
    console_handler.addFilter(context_filter)

    file_handler = TimedRotatingFileHandler(
        filename=Path(log_dir) / CONFIG.logging.json_filename,
        when="midnight",
        backupCount=CONFIG.logging.retention_days,
        encoding="utf-8",
    )
    file_handler.setLevel(getattr(logging, CONFIG.logging.file_level.upper(), logging.INFO))
    file_handler.setFormatter(JsonLogFormatter())
    file_handler.addFilter(context_filter)

    root_logger.addHandler(console_handler)
    root_logger.addHandler(file_handler)

    _CONFIGURED = True


def get_logger(name: str) -> logging.Logger:
    configure_logging()
    return logging.getLogger(name)
