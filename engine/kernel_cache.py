"""Versioned, transactional persistent cache for confirmed kernel configurations and fallback decisions."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Optional

import torch


CACHE_SCHEMA_VERSION = 1


def compute_kernel_source_hash(kernel_path: Optional[Path] = None) -> str:
    if kernel_path is not None and kernel_path.is_file():
        return hashlib.sha256(kernel_path.read_bytes()).hexdigest()[:16]
    return "builtin_v1"


def build_cache_key(
    gpu_name: str,
    compute_capability: str,
    operator_type: str,
    M: int,
    N: int,
    K: int,
    dtype: str,
    layout: str = "row_major",
    kernel_source_hash: str = "builtin_v1",
    execution_mode: str = "eager",
    triton_version: Optional[str] = None,
) -> str:
    payload = {
        "schema": CACHE_SCHEMA_VERSION,
        "gpu_name": gpu_name,
        "cc": compute_capability,
        "op": operator_type,
        "shape": [M, N, K],
        "dtype": dtype,
        "layout": layout,
        "kernel_hash": kernel_source_hash,
        "mode": execution_mode,
        "torch": str(torch.__version__),
        "triton": triton_version or "none",
    }
    raw = json.dumps(payload, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


class VersionedKernelCache:
    """Thread/process-safe SQLite cache storing only JSON configs and measured evidence."""

    def __init__(self, cache_db_path: str | Path = "ackt_kernel_cache.db"):
        self.db_path = Path(cache_db_path)
        self._init_db()

    def _init_db(self) -> None:
        with closing(sqlite3.connect(str(self.db_path), timeout=10.0)) as conn:
            with conn:
                conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS kernel_cache (
                        cache_key TEXT PRIMARY KEY,
                        schema_version INTEGER,
                        gpu_name TEXT,
                        compute_capability TEXT,
                        operator_type TEXT,
                        M INTEGER,
                        N INTEGER,
                        K INTEGER,
                        dtype TEXT,
                        kernel_source_hash TEXT,
                        decision_json TEXT,
                        config_json TEXT,
                        confirmed_latency_ms REAL,
                        baseline_latency_ms REAL,
                        valid INTEGER DEFAULT 1,
                        updated_at DATETIME DEFAULT CURRENT_TIMESTAMP
                    )
                """)

    def get(self, cache_key: str) -> Optional[Dict[str, Any]]:
        try:
            with closing(sqlite3.connect(str(self.db_path), timeout=10.0)) as conn:
                row = conn.execute(
                    """
                    SELECT decision_json, config_json, confirmed_latency_ms, baseline_latency_ms, valid, schema_version
                    FROM kernel_cache WHERE cache_key = ?
                    """,
                    (cache_key,),
                ).fetchone()
            if not row or int(row[4]) != 1 or int(row[5]) != CACHE_SCHEMA_VERSION:
                return None
            return {
                "cache_key": cache_key,
                "decision": json.loads(row[0]),
                "config": json.loads(row[1]) if row[1] else None,
                "confirmed_latency_ms": row[2],
                "baseline_latency_ms": row[3],
                "cache_hit": True,
            }
        except Exception:
            # Corruption recovery: treat unreadable entry as cache miss
            return None

    def put(
        self,
        cache_key: str,
        gpu_name: str,
        compute_capability: str,
        operator_type: str,
        M: int,
        N: int,
        K: int,
        dtype: str,
        kernel_source_hash: str,
        decision: Dict[str, Any],
        config: Optional[Dict[str, Any]],
        confirmed_latency_ms: Optional[float],
        baseline_latency_ms: float,
    ) -> None:
        with closing(sqlite3.connect(str(self.db_path), timeout=10.0)) as conn:
            with conn:
                conn.execute(
                    """
                    INSERT INTO kernel_cache (
                        cache_key, schema_version, gpu_name, compute_capability, operator_type,
                        M, N, K, dtype, kernel_source_hash, decision_json, config_json,
                        confirmed_latency_ms, baseline_latency_ms, valid
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        decision_json = excluded.decision_json,
                        config_json = excluded.config_json,
                        confirmed_latency_ms = excluded.confirmed_latency_ms,
                        baseline_latency_ms = excluded.baseline_latency_ms,
                        valid = 1,
                        updated_at = CURRENT_TIMESTAMP
                    """,
                    (
                        cache_key, CACHE_SCHEMA_VERSION, gpu_name, compute_capability, operator_type,
                        M, N, K, dtype, kernel_source_hash, json.dumps(decision),
                        json.dumps(config) if config is not None else None,
                        confirmed_latency_ms, baseline_latency_ms,
                    ),
                )

    def invalidate(self, cache_key: str) -> int:
        with closing(sqlite3.connect(str(self.db_path), timeout=10.0)) as conn:
            with conn:
                cur = conn.execute("UPDATE kernel_cache SET valid = 0 WHERE cache_key = ?", (cache_key,))
                return cur.rowcount
