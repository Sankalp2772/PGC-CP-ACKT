import sqlite3
import json
from dataclasses import dataclass
from typing import List, Dict, Any, Optional

@dataclass
class TuningRecord:
    gpu_name: str
    compute_capability: str
    operator: str
    M: int
    N: int
    K: int
    dtype: str
    config_json: str
    search_strategy: str
    trial_index: int
    latency_ms: float
    throughput_metric: float  # TFLOPS for GEMM, GB/s for memory-bound ops
    valid: bool
    sm_count: int = 0
    l2_cache_mb: float = 0.0
    mem_bw_gbps: float = 0.0

class KnowledgeBase:
    def __init__(self, db_path: str = "pgc_autotuner.db"):
        self.conn = sqlite3.connect(db_path)
        self._create_tables()

    def _create_tables(self):
        with self.conn:
            # Table 1: Extracted model operators & shapes (M1 + M2)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS model_workloads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT,
                    operator TEXT,
                    M INTEGER,
                    N INTEGER,
                    K INTEGER,
                    dtype TEXT,
                    occurrence_count INTEGER,
                    baseline_latency_ms REAL,
                    baseline_throughput REAL,
                    UNIQUE(model_name, operator, M, N, K, dtype)
                )
            """)
            # Table 2: Kernel tuning history across search strategies (M4 + M5)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS tuning_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    gpu_name TEXT,
                    compute_capability TEXT,
                    operator TEXT,
                    M INTEGER,
                    N INTEGER,
                    K INTEGER,
                    dtype TEXT,
                    config_json TEXT,
                    search_strategy TEXT,
                    trial_index INTEGER,
                    latency_ms REAL,
                    throughput_metric REAL,
                    valid INTEGER,
                    sm_count INTEGER DEFAULT 0,
                    l2_cache_mb REAL DEFAULT 0.0,
                    mem_bw_gbps REAL DEFAULT 0.0,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            existing_cols = {
                row[1] for row in self.conn.execute("PRAGMA table_info(tuning_records)").fetchall()
            }
            for col_name, col_def in [
                ("sm_count", "INTEGER DEFAULT 0"),
                ("l2_cache_mb", "REAL DEFAULT 0.0"),
                ("mem_bw_gbps", "REAL DEFAULT 0.0"),
            ]:
                if col_name not in existing_cols:
                    self.conn.execute(f"ALTER TABLE tuning_records ADD COLUMN {col_name} {col_def}")
            self.conn.execute("""
                CREATE INDEX IF NOT EXISTS idx_tuning_shape
                ON tuning_records(operator, M, N, K, dtype)
            """)

    def upsert_workload(
        self, model_name: str, operator: str, M: int, N: int, K: int,
        dtype: str, count: int, baseline_ms: float, baseline_tput: float
    ):
        with self.conn:
            self.conn.execute("""
                INSERT INTO model_workloads (
                    model_name, operator, M, N, K, dtype,
                    occurrence_count, baseline_latency_ms, baseline_throughput
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_name, operator, M, N, K, dtype) DO UPDATE SET
                    occurrence_count = excluded.occurrence_count,
                    baseline_latency_ms = excluded.baseline_latency_ms,
                    baseline_throughput = excluded.baseline_throughput
            """, (model_name, operator, M, N, K, dtype, count, baseline_ms, baseline_tput))

    def insert_tuning_record(self, rec: TuningRecord):
        with self.conn:
            self.conn.execute("""
                INSERT INTO tuning_records (
                    gpu_name, compute_capability, operator, M, N, K, dtype,
                    config_json, search_strategy, trial_index,
                    latency_ms, throughput_metric, valid
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                rec.gpu_name, rec.compute_capability, rec.operator,
                rec.M, rec.N, rec.K, rec.dtype, rec.config_json,
                rec.search_strategy, rec.trial_index,
                rec.latency_ms, rec.throughput_metric, int(rec.valid)
            ))

    def fetch_all_valid(self, operator: str = "GEMM") -> List[Dict[str, Any]]:
        cursor = self.conn.execute("""
            SELECT M, N, K, dtype, config_json, latency_ms, throughput_metric
            FROM tuning_records
            WHERE operator = ? AND valid = 1
        """, (operator,))
        return [
            {
                "M": r[0], "N": r[1], "K": r[2], "dtype": r[3],
                "config": json.loads(r[4]),
                "latency_ms": r[5], "throughput": r[6]
            }
            for r in cursor.fetchall()
        ]

    def get_best_config(self, operator: str, M: int, N: int, K: int) -> Optional[Dict[str, Any]]:
        cursor = self.conn.execute("""
            SELECT config_json, latency_ms, throughput_metric
            FROM tuning_records
            WHERE operator = ? AND M = ? AND N = ? AND K = ? AND valid = 1
            ORDER BY latency_ms ASC LIMIT 1
        """, (operator, M, N, K))
        row = cursor.fetchone()
        if row:
            return {"config": json.loads(row[0]), "latency_ms": row[1], "throughput": row[2]}
        return None
