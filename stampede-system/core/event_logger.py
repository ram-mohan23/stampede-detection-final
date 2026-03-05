"""Event logger with NumPy-safe JSON serialization."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

from core.utils import numpy_to_native


DEFAULT_LOG_DIR = Path(__file__).resolve().parents[1] / "logs"
DEFAULT_LOG_FILE = DEFAULT_LOG_DIR / "events.jsonl"
DEFAULT_CRITICAL_LOG_FILE = DEFAULT_LOG_DIR / "critical_events.jsonl"


def log_event(event: Dict[str, Any], log_file: Path = DEFAULT_LOG_FILE) -> None:
    """Append every event to JSONL log."""
    log_file.parent.mkdir(parents=True, exist_ok=True)

    payload = dict(event)
    payload["timestamp_utc"] = datetime.utcnow().isoformat() + "Z"
    safe_payload = numpy_to_native(payload)

    with log_file.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(safe_payload, ensure_ascii=False) + "\n")


def log_if_critical(event: Dict[str, Any], log_file: Path = DEFAULT_CRITICAL_LOG_FILE) -> bool:
    """Append event to critical JSONL only when risk level is CRITICAL."""
    risk_level = str(event.get("risk_level", "")).upper()
    if risk_level != "CRITICAL":
        return False

    log_event(event, log_file=log_file)
    return True


def read_events(log_file: Path, limit: int = 200) -> List[Dict[str, Any]]:
    """Read recent events from a JSONL file."""
    if not log_file.exists():
        return []

    lines = log_file.read_text(encoding="utf-8").splitlines()
    lines = lines[-max(1, int(limit)) :]
    events: List[Dict[str, Any]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events
