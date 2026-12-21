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

            # Extended research-grade tables (Phase 9)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT,
                    model_version TEXT,
                    weight_provenance TEXT,
                    batch_size INTEGER,
                    sequence_length INTEGER,
                    dtype TEXT,
                    timestamp TEXT,
                    UNIQUE(model_name, model_version, batch_size, sequence_length, dtype)
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS extracted_workloads (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workload_id TEXT UNIQUE,
                    model_name TEXT,
                    model_version TEXT,
                    layer_name TEXT,
                    operator_type TEXT,
                    input_shapes_json TEXT,
                    output_shapes_json TEXT,
                    M INTEGER,
                    N INTEGER,
                    K INTEGER,
                    dtype TEXT,
                    batch_size INTEGER,
                    sequence_length INTEGER,
                    frequency INTEGER,
                    baseline_latency_ms REAL,
                    peak_memory_mb REAL,
                    gpu_name TEXT,
                    compute_capability TEXT,
                    timestamp TEXT,
                    extraction_method TEXT,
                    weight_provenance TEXT,
                    conv_details_json TEXT,
                    simulation INTEGER DEFAULT 0
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS baseline_measurements (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workload_id TEXT,
                    operator_type TEXT,
                    M INTEGER,
                    N INTEGER,
                    K INTEGER,
                    dtype TEXT,
                    gpu_name TEXT,
                    compute_capability TEXT,
                    median_latency_ms REAL,
                    p50_latency_ms REAL,
                    p90_latency_ms REAL,
                    p99_latency_ms REAL,
                    cold_start_latency_ms REAL,
                    throughput REAL,
                    peak_memory_mb REAL,
                    timestamp TEXT,
                    simulation INTEGER DEFAULT 0
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS tuning_trials (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workload_id TEXT,
                    operator_type TEXT,
                    configuration_json TEXT,
                    search_strategy TEXT,
                    trial_index INTEGER,
                    compile_time_ms REAL,
                    validation_passed INTEGER,
                    max_abs_error REAL,
                    median_latency_ms REAL,
                    p50_latency_ms REAL,
                    p90_latency_ms REAL,
                    p99_latency_ms REAL,
                    cold_start_latency_ms REAL,
                    throughput REAL,
                    memory_used_mb REAL,
                    search_wall_time_s REAL,
                    confirmation_latency_ms REAL,
                    baseline_latency_ms REAL,
                    speedup REAL,
                    selected INTEGER,
                    fallback_used INTEGER,
                    failure_reason TEXT,
                    gpu_name TEXT,
                    compute_capability TEXT,
                    simulation INTEGER DEFAULT 0,
                    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS selected_kernels (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    workload_id TEXT,
                    operator_type TEXT,
                    layer_name TEXT,
                    M INTEGER,
                    N INTEGER,
                    K INTEGER,
                    custom_kernel_is_correct INTEGER,
                    custom_kernel_confirmed_latency_ms REAL,
                    baseline_latency_ms REAL,
                    custom_kernel_speedup REAL,
                    speedup_threshold REAL,
                    selected_custom_kernel INTEGER,
                    decision_reason TEXT,
                    selected_config_json TEXT,
                    gpu_name TEXT,
                    timestamp TEXT
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS end_to_end_benchmarks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_name TEXT,
                    model_version TEXT,
                    weight_provenance TEXT,
                    gpu_name TEXT,
                    compute_capability TEXT,
                    batch_size INTEGER,
                    sequence_length INTEGER,
                    dtype TEXT,
                    baseline_total_latency_ms REAL,
                    baseline_p50_ms REAL,
                    baseline_p90_ms REAL,
                    baseline_p99_ms REAL,
                    baseline_throughput REAL,
                    tuned_total_latency_ms REAL,
                    tuned_p50_ms REAL,
                    tuned_p90_ms REAL,
                    tuned_p99_ms REAL,
                    tuned_throughput REAL,
                    speedup REAL,
                    training_step_baseline_ms REAL,
                    training_step_tuned_ms REAL,
                    peak_gpu_memory_baseline_mb REAL,
                    peak_gpu_memory_tuned_mb REAL,
                    operators_extracted INTEGER,
                    operators_tuned INTEGER,
                    operators_patched INTEGER,
                    baseline_fallbacks INTEGER,
                    numerical_output_error REAL,
                    accuracy_metric_name TEXT,
                    accuracy_baseline REAL,
                    accuracy_tuned REAL,
                    tuning_overhead_s REAL,
                    break_even_inferences INTEGER,
                    simulation INTEGER DEFAULT 0,
                    timestamp TEXT
                )
            """)
            self.conn.execute("""
                CREATE TABLE IF NOT EXISTS experiment_metadata (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    experiment_id TEXT UNIQUE,
                    seed INTEGER,
                    mode TEXT,
                    multi_gpu_mode TEXT,
                    gpus_json TEXT,
                    python_version TEXT,
                    torch_version TEXT,
                    triton_version TEXT,
                    speedup_threshold REAL,
                    timestamp TEXT,
                    notes TEXT
                )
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

    def fetch_all_valid(
        self,
        operator: str = "GEMM",
        gpu_name: Optional[str] = None,
        dtype: Optional[str] = None,
        exclude_shape: Optional[tuple] = None,
        exclude_simulation: bool = True,
    ) -> List[Dict[str, Any]]:
        """
        Fetch valid tuning records with optional cohort/shape isolation filters
        to prevent cross-GPU or held-out shape leakage.
        """
        # Prefer tuning_trials if populated for the requested cohort, else fall back to tuning_records
        rows: List[Dict[str, Any]] = []
        has_trials = self.conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tuning_trials'"
        ).fetchone()
        if has_trials:
            query = """
                SELECT w.M, w.N, w.K, w.dtype, t.configuration_json, t.median_latency_ms,
                       t.throughput, t.gpu_name, t.simulation
                FROM tuning_trials t
                JOIN extracted_workloads w ON t.workload_id = w.workload_id
                WHERE t.operator_type = ? AND t.validation_passed = 1 AND t.median_latency_ms IS NOT NULL
            """
            params: List[Any] = [operator]
            if exclude_simulation:
                query += " AND t.simulation = 0"
            if gpu_name:
                query += " AND t.gpu_name = ?"
                params.append(gpu_name)
            if dtype:
                query += " AND w.dtype = ?"
                params.append(dtype)
            for r in self.conn.execute(query, params).fetchall():
                shape = (int(r[0]), int(r[1]), int(r[2]))
                if exclude_shape and shape == tuple(exclude_shape):
                    continue
                rows.append({
                    "M": shape[0], "N": shape[1], "K": shape[2], "dtype": r[3],
                    "config": json.loads(r[4]),
                    "latency_ms": float(r[5]), "throughput": float(r[6]),
                    "gpu_name": r[7],
                })

        if rows:
            return rows

        query_legacy = """
            SELECT M, N, K, dtype, config_json, latency_ms, throughput_metric, gpu_name
            FROM tuning_records
            WHERE operator = ? AND valid = 1
        """
        params_leg: List[Any] = [operator]
        if gpu_name:
            query_legacy += " AND gpu_name = ?"
            params_leg.append(gpu_name)
        if dtype:
            query_legacy += " AND dtype = ?"
            params_leg.append(dtype)
        for r in self.conn.execute(query_legacy, params_leg).fetchall():
            shape = (int(r[0]), int(r[1]), int(r[2]))
            if exclude_shape and shape == tuple(exclude_shape):
                continue
            rows.append({
                "M": shape[0], "N": shape[1], "K": shape[2], "dtype": r[3],
                "config": json.loads(r[4]),
                "latency_ms": float(r[5]), "throughput": float(r[6]),
                "gpu_name": r[7],
            })
        return rows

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

    def upsert_model_record(
        self, model_name: str, model_version: str, weight_provenance: str,
        batch_size: int, sequence_length: Optional[int], dtype: str, timestamp: str
    ):
        with self.conn:
            self.conn.execute("""
                INSERT INTO models (
                    model_name, model_version, weight_provenance,
                    batch_size, sequence_length, dtype, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(model_name, model_version, batch_size, sequence_length, dtype) DO UPDATE SET
                    weight_provenance = excluded.weight_provenance,
                    timestamp = excluded.timestamp
            """, (model_name, model_version, weight_provenance, batch_size, sequence_length, dtype, timestamp))

    def upsert_extracted_workload(self, rec: Any):
        with self.conn:
            self.conn.execute("""
                INSERT INTO extracted_workloads (
                    workload_id, model_name, model_version, layer_name, operator_type,
                    input_shapes_json, output_shapes_json, M, N, K, dtype,
                    batch_size, sequence_length, frequency, baseline_latency_ms,
                    peak_memory_mb, gpu_name, compute_capability, timestamp,
                    extraction_method, weight_provenance, conv_details_json, simulation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(workload_id) DO UPDATE SET
                    frequency = excluded.frequency,
                    baseline_latency_ms = excluded.baseline_latency_ms,
                    peak_memory_mb = excluded.peak_memory_mb,
                    timestamp = excluded.timestamp,
                    simulation = excluded.simulation
            """, (
                rec.workload_id, rec.model_name, rec.model_version, rec.layer_name, rec.operator_type,
                json.dumps(rec.input_shapes), json.dumps(rec.output_shapes),
                rec.M, rec.N, rec.K, rec.dtype, rec.batch_size, rec.sequence_length,
                rec.frequency, rec.baseline_latency_ms, rec.peak_memory_mb,
                rec.gpu_name, rec.compute_capability, rec.timestamp,
                rec.extraction_method, rec.weight_provenance,
                rec.conv_details.model_dump_json() if rec.conv_details else None,
                int(rec.simulation),
            ))

    def insert_baseline_measurement(
        self, workload_id: str, operator_type: str, M: int, N: int, K: int, dtype: str,
        gpu_name: str, compute_capability: str, median_ms: float, p50_ms: float,
        p90_ms: float, p99_ms: float, cold_ms: float, throughput: float,
        peak_memory_mb: float, timestamp: str, simulation: bool = False
    ):
        with self.conn:
            self.conn.execute("""
                INSERT INTO baseline_measurements (
                    workload_id, operator_type, M, N, K, dtype, gpu_name, compute_capability,
                    median_latency_ms, p50_latency_ms, p90_latency_ms, p99_latency_ms,
                    cold_start_latency_ms, throughput, peak_memory_mb, timestamp, simulation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                workload_id, operator_type, M, N, K, dtype, gpu_name, compute_capability,
                median_ms, p50_ms, p90_ms, p99_ms, cold_ms, throughput,
                peak_memory_mb, timestamp, int(simulation)
            ))

    def insert_tuning_trial(self, rec: Any):
        with self.conn:
            self.conn.execute("""
                INSERT INTO tuning_trials (
                    workload_id, operator_type, configuration_json, search_strategy,
                    trial_index, compile_time_ms, validation_passed, max_abs_error,
                    median_latency_ms, p50_latency_ms, p90_latency_ms, p99_latency_ms,
                    cold_start_latency_ms, throughput, memory_used_mb, search_wall_time_s,
                    confirmation_latency_ms, baseline_latency_ms, speedup,
                    selected, fallback_used, failure_reason, gpu_name, compute_capability, simulation
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                rec.workload_id, rec.operator_type, json.dumps(rec.configuration),
                rec.search_strategy, rec.trial_index, rec.compile_time_ms,
                int(rec.validation_passed), rec.max_abs_error,
                rec.median_latency_ms, rec.p50_latency_ms, rec.p90_latency_ms, rec.p99_latency_ms,
                rec.cold_start_latency_ms, rec.throughput, rec.memory_used_mb,
                rec.search_wall_time_s, rec.confirmation_latency_ms,
                rec.baseline_latency_ms, rec.speedup, int(rec.selected),
                int(rec.fallback_used), rec.failure_reason, rec.gpu_name,
                rec.compute_capability, int(rec.simulation)
            ))

    def insert_selected_kernel(self, dec: Any):
        with self.conn:
            self.conn.execute("""
                INSERT INTO selected_kernels (
                    workload_id, operator_type, layer_name, M, N, K,
                    custom_kernel_is_correct, custom_kernel_confirmed_latency_ms,
                    baseline_latency_ms, custom_kernel_speedup, speedup_threshold,
                    selected_custom_kernel, decision_reason, selected_config_json,
                    gpu_name, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                dec.workload_id, dec.operator_type, dec.layer_name, dec.M, dec.N, dec.K,
                int(dec.custom_kernel_is_correct), dec.custom_kernel_confirmed_latency_ms,
                dec.baseline_latency_ms, dec.custom_kernel_speedup, dec.speedup_threshold,
                int(dec.selected_custom_kernel), dec.decision_reason,
                json.dumps(dec.selected_config) if dec.selected_config else None,
                dec.gpu_name, dec.timestamp
            ))

    def insert_end_to_end_benchmark(self, rec: Any):
        with self.conn:
            self.conn.execute("""
                INSERT INTO end_to_end_benchmarks (
                    model_name, model_version, weight_provenance, gpu_name, compute_capability,
                    batch_size, sequence_length, dtype, baseline_total_latency_ms,
                    baseline_p50_ms, baseline_p90_ms, baseline_p99_ms, baseline_throughput,
                    tuned_total_latency_ms, tuned_p50_ms, tuned_p90_ms, tuned_p99_ms,
                    tuned_throughput, speedup, training_step_baseline_ms, training_step_tuned_ms,
                    peak_gpu_memory_baseline_mb, peak_gpu_memory_tuned_mb,
                    operators_extracted, operators_tuned, operators_patched,
                    baseline_fallbacks, numerical_output_error, accuracy_metric_name,
                    accuracy_baseline, accuracy_tuned, tuning_overhead_s,
                    break_even_inferences, simulation, timestamp
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                rec.model_name, rec.model_version, rec.weight_provenance,
                rec.gpu_name, rec.compute_capability, rec.batch_size, rec.sequence_length,
                rec.dtype, rec.baseline_total_latency_ms, rec.baseline_p50_ms,
                rec.baseline_p90_ms, rec.baseline_p99_ms, rec.baseline_throughput,
                rec.tuned_total_latency_ms, rec.tuned_p50_ms, rec.tuned_p90_ms,
                rec.tuned_p99_ms, rec.tuned_throughput, rec.speedup,
                rec.training_step_baseline_ms, rec.training_step_tuned_ms,
                rec.peak_gpu_memory_baseline_mb, rec.peak_gpu_memory_tuned_mb,
                rec.operators_extracted, rec.operators_tuned, rec.operators_patched,
                rec.baseline_fallbacks, rec.numerical_output_error, rec.accuracy_metric_name,
                rec.accuracy_baseline, rec.accuracy_tuned, rec.tuning_overhead_s,
                rec.break_even_inferences, int(rec.simulation), rec.timestamp
            ))

    def upsert_experiment_metadata(self, meta: Any):
        with self.conn:
            self.conn.execute("""
                INSERT INTO experiment_metadata (
                    experiment_id, seed, mode, multi_gpu_mode, gpus_json,
                    python_version, torch_version, triton_version,
                    speedup_threshold, timestamp, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(experiment_id) DO UPDATE SET
                    notes = excluded.notes,
                    timestamp = excluded.timestamp
            """, (
                meta.experiment_id, meta.seed, meta.mode, meta.multi_gpu_mode,
                json.dumps([g.model_dump() for g in meta.gpus]),
                meta.python_version, meta.torch_version, meta.triton_version,
                meta.speedup_threshold, meta.timestamp, meta.notes
            ))
