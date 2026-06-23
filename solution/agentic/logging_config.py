"""
Structured logging configuration for UDA-Hub.

Emits JSON-lines (one JSON object per line) to both a file and console.
Each log record includes: timestamp, event, agent, and structured payload.
Logs are machine-parseable and searchable with grep/jq.

Usage:
    from agentic.logging_config import get_logger
    logger = get_logger("supervisor")
    logger.info("route", extra={"payload": {"next_step": "classifier", "reason": "not_classified"}})
"""

import json
import logging
import os
from datetime import datetime, timezone


LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "logs")
LOG_FILE = os.path.join(LOG_DIR, "uda_hub.jsonl")


class JSONFormatter(logging.Formatter):
    """Formats log records as single-line JSON objects (JSONL)."""

    def format(self, record: logging.LogRecord) -> str:
        log_entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "agent": record.name.replace("uda_hub.", ""),
            "event": record.getMessage(),
        }
        # Include structured payload if provided
        payload = getattr(record, "payload", None)
        if payload is not None:
            log_entry["data"] = payload
        return json.dumps(log_entry, default=str)


def setup_logging(log_file: str = LOG_FILE, level: int = logging.INFO) -> None:
    """
    Configure the uda_hub logger hierarchy with JSON-lines output.
    Call once at application startup.
    """
    os.makedirs(os.path.dirname(log_file), exist_ok=True)

    root_logger = logging.getLogger("uda_hub")
    root_logger.setLevel(level)

    # Avoid duplicate handlers on repeated calls
    if root_logger.handlers:
        return

    json_formatter = JSONFormatter()

    # File handler (JSONL)
    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setFormatter(json_formatter)
    root_logger.addHandler(file_handler)

    # Console handler (JSONL)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(json_formatter)
    root_logger.addHandler(console_handler)


def get_logger(agent_name: str) -> logging.Logger:
    """
    Get a child logger under the uda_hub namespace.
    Example: get_logger("supervisor") -> logging.getLogger("uda_hub.supervisor")
    """
    return logging.getLogger(f"uda_hub.{agent_name}")


def reset_log_file(log_file: str = LOG_FILE) -> None:
    """Clear the log file (useful for demo runs)."""
    os.makedirs(os.path.dirname(log_file), exist_ok=True)
    with open(log_file, "w") as f:
        f.write("")
