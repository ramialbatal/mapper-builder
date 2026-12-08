"""SQLite cache for embeddings and judge decisions.

Re-running a build or a mapping never pays twice for the same text with the
same model settings. Safe to delete at any time.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any

import numpy as np


class Cache:
    def __init__(self, path: Path | None):
        self.path = path
        self._lock = threading.Lock()
        self._conn: sqlite3.Connection | None = None
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(path), check_same_thread=False)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS vectors (ns TEXT, key TEXT, dim INTEGER, data BLOB, "
                "PRIMARY KEY (ns, key))"
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS blobs (ns TEXT, key TEXT, data TEXT, PRIMARY KEY (ns, key))"
            )
            self._conn.commit()

    @property
    def enabled(self) -> bool:
        return self._conn is not None

    def get_vectors(self, namespace: str, keys: list[str]) -> dict[str, np.ndarray]:
        if not self._conn or not keys:
            return {}
        found: dict[str, np.ndarray] = {}
        with self._lock:
            for start in range(0, len(keys), 500):
                chunk = keys[start : start + 500]
                marks = ",".join("?" for _ in chunk)
                cursor = self._conn.execute(
                    f"SELECT key, data FROM vectors WHERE ns = ? AND key IN ({marks})",
                    [namespace, *chunk],
                )
                for key, data in cursor:
                    found[key] = np.frombuffer(data, dtype=np.float32)
        return found

    def put_vectors(self, namespace: str, keys: list[str], vectors: np.ndarray) -> None:
        if not self._conn or not keys:
            return
        rows = [
            (namespace, key, int(vectors.shape[1]), np.asarray(vec, dtype=np.float32).tobytes())
            for key, vec in zip(keys, vectors)
        ]
        with self._lock:
            self._conn.executemany("INSERT OR REPLACE INTO vectors VALUES (?, ?, ?, ?)", rows)
            self._conn.commit()

    def get_json(self, namespace: str, key: str) -> Any | None:
        if not self._conn:
            return None
        with self._lock:
            row = self._conn.execute(
                "SELECT data FROM blobs WHERE ns = ? AND key = ?", (namespace, key)
            ).fetchone()
        return json.loads(row[0]) if row else None

    def put_json(self, namespace: str, key: str, value: Any) -> None:
        if not self._conn:
            return
        with self._lock:
            self._conn.execute(
                "INSERT OR REPLACE INTO blobs VALUES (?, ?, ?)",
                (namespace, key, json.dumps(value, ensure_ascii=False)),
            )
            self._conn.commit()

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None
