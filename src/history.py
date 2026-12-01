"""
History logger for the Saturation Observatory Streamlit app.

Records every significant event (dataset switch, run launch, prediction,
query inspection) with a UTC timestamp into  project_history.json  at
the project root.  Designed to be called from app.py without side-effects.
"""
from __future__ import annotations

import json
import pathlib
from datetime import datetime, timezone
from typing import Any


def _history_path(root: pathlib.Path) -> pathlib.Path:
    return root / "project_history.json"


def load_history(root: pathlib.Path) -> list[dict]:
    """Load existing history list; return [] if file does not exist or is corrupt."""
    path = _history_path(root)
    if not path.exists():
        return []
    try:
        raw = path.read_text(encoding="utf-8")
        data = json.loads(raw)
        if isinstance(data, list):
            return data
    except (json.JSONDecodeError, OSError):
        pass
    return []


def append_event(root: pathlib.Path, event_type: str, payload: dict[str, Any]) -> None:
    """Thread-safe (single-process) append of one event to project_history.json."""
    history = load_history(root)
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event_type,
        **payload,
    }
    history.append(entry)
    path = _history_path(root)
    path.write_text(json.dumps(history, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Convenience wrappers called from app.py
# ---------------------------------------------------------------------------

def log_dataset_switch(root: pathlib.Path, from_ds: str, to_ds: str, file: str = "") -> None:
    append_event(root, "dataset_switch", {"from": from_ds, "to": to_ds, "file": file})


def log_run_launch(root: pathlib.Path, config: dict[str, Any]) -> None:
    append_event(root, "run_launch", {"config": config})


def log_run_complete(root: pathlib.Path, run_name: str, summary: dict[str, Any]) -> None:
    append_event(root, "run_complete", {"run_name": run_name, "summary": summary})


def log_query_inspect(root: pathlib.Path, query_id: str, method: str, result: dict[str, Any]) -> None:
    append_event(root, "query_inspect", {"query_id": query_id, "method": method, **result})


def log_prediction(root: pathlib.Path, question: str, predicted_k: int, stop_reason: str, answer_f1: float) -> None:
    append_event(root, "prediction", {
        "question": question,
        "predicted_k": predicted_k,
        "stop_reason": stop_reason,
        "answer_f1": answer_f1,
    })
