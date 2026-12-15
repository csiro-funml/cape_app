"""Append-only log of the expert feedback given in a workspace.

Each backend appends one JSON object per line to <directory>/<workspace>.jsonl and keeps appending across restarts,
so the file outlives the in-memory session. Without a directory nothing is written.
"""
from __future__ import annotations

import json
import sys
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class EventLog:
    def __init__(self, directory: str | None, workspace: str) -> None:
        self.workspace = workspace
        self.path = Path(directory) / f"{workspace}.jsonl" if directory else None
        if self.path is not None:
            # Expert answers may be unpublished research data, so keep them private to the demo's user.
            self.path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, event: str, **fields: Any) -> None:
        if self.path is None:
            return
        record = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                  "workspace": self.workspace, "event": event, **fields}
        line = json.dumps(record, default=str, separators=(",", ":")) + "\n"
        try:
            with self._lock, self.path.open("a", encoding="utf-8") as handle:
                handle.write(line)
        except OSError as exc:
            # A full disk must not stop experts from working; the backend's own log shows what was lost.
            print(f"Could not write to the event log {self.path}: {exc}", file=sys.stderr)
