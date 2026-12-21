import json
from contextlib import closing
from os import environ
from pathlib import Path
import sqlite3
from subprocess import CalledProcessError

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from engine.gemm_experiment import WORKLOADS, live_search


ROOT = Path(__file__).resolve().parents[1]
DB_PATH = ROOT / "pgc_autotuner.db"
BUNDLED_STUDY = ROOT / "results" / "gemm_study_rtx2050.json"
STUDY_PATH = ROOT / environ.get("ACKT_STUDY_PATH", str(BUNDLED_STUDY))


@st.cache_data(max_entries=2)
def load_history(path, modified_ns):
    with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as conn:
        tables = {
            r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
        def _read(name):
            return pd.read_sql_query(f"SELECT * FROM {name}", conn) if name in tables else pd.DataFrame()
        return {
            "workloads": _read("model_workloads"),
            "tuning": _read("tuning_records"),
            "e2e": _read("e2e_benchmarks"),
            "extracted_workloads": _read("extracted_workloads"),
            "tuning_trials": _read("tuning_trials"),
            "selected_kernels": _read("selected_kernels"),
            "end_to_end_benchmarks": _read("end_to_end_benchmarks"),
            "experiment_metadata": _read("experiment_metadata"),
        }


st.set_page_config(page_title="PGC-CP-ACKT | CUDA Kernel Autotuner", layout="wide")
st.title("PGC-CP-ACKT: Automatic CUDA Kernel Tuning")
st.caption("Workload-level extraction, multi-operator Triton tuning, fallback policy, and reproducible GEMM study")
st.session_state.setdefault("gemm_live_result", None)

(
    tab_study,
    tab_live,
    tab_extract,
    tab_tune,
    tab_search,
    tab_e2e,
    tab_fallback,
    tab_hw,
    tab_walkthrough,
    tab_history,
) = st.tabs(
    [
        "Measured GEMM study",
        "Run on this GPU",
        "Workload extraction",
        "Kernel tuning",
        "Search strategy comparison",
        "End-to-end model comparison",
        "Fallback decisions",
        "Hardware comparison",
        "Research methodology",
        "Raw experiment history",
    ],
    key="active_view",
    on_change="rerun",
)

if tab_study.open:
    with tab_study:
        if not STUDY_PATH.is_file():
            st.info(f"No study artifact found at {STUDY_PATH}. Run python -m scripts.run_gemm_study to collect measurements.")
        else:
            blob = STUDY_PATH.read_bytes()
            study = json.loads(blob)
            panels = study["panels"]
            info = panels[0]["metadata"]
            st.subheader(f"{info['gpu']} · FP16 GEMM")
            st.caption(
                f"{len(panels)} workloads · {study['candidate_count']} candidates per workload · "
                f"{info['samples_per_pass']} timing samples per pass · two measurement passes"
            )
            st.markdown("How close does each search policy get to the fastest measured configuration at the same trial budget?")
            summary = pd.DataFrame(study["summary"])
            st.line_chart(summary, x="budget", y="mean_regret_pct", color="policy",
                          x_label="Attempted trials", y_label="Mean regret (%)")
            st.caption(
                "Lower is better. Regret compares the confirmed winner to the fastest confirmed "
                "configuration in the same sampled panel. Random seeds are averaged within each shape."
            )
            if STUDY_PATH == BUNDLED_STUDY:
                st.caption("A timing discrepancy on the unaligned case raised the random-search mean at 8 and 16 attempts.")
            summary["95% bootstrap interval"] = summary["bootstrap_95_pct"].map(
                lambda bounds: f"{bounds[0]:.1f}–{bounds[1]:.1f}%" if bounds[0] is not None else "—"
            )
            summary["Successful runs"] = summary.apply(
                lambda r: f"{r['successful_runs']}/{r['total_runs']}", axis=1
            )
            st.dataframe(
                summary[["policy", "budget", "mean_regret_pct", "95% bootstrap interval", "Successful runs"]],
                hide_index=True,
                column_config={"mean_regret_pct": st.column_config.NumberColumn("Mean regret (%)", format="%.1f")},
            )
            name = st.selectbox("Inspect a workload", [panel["workload"] for panel in panels])
            panel = next(panel for panel in panels if panel["workload"] == name)
            shape = " × ".join(map(str, panel["shape"]))
            st.caption(f"M × N × K = {shape}. Best candidate selected on the search pass and timed again.")
            base_ms = panel["baseline"]["confirmation"]["median_ms"]
            winner = next(trial for trial in panel["trials"] if trial["trial"] == panel["winner_trial"])
            winner_ms = winner["confirmation"]["median_ms"]
            fixed = next(trial for trial in panel["trials"] if trial["config"] == study["fixed_config"])
            fixed_ms = fixed.get("confirmation", {}).get("median_ms")
            with st.container(horizontal=True):
                st.metric("PyTorch", f"{base_ms * 1000:.2f} µs", border=True)
                st.metric("Fixed Triton tile", f"{fixed_ms * 1000:.2f} µs" if fixed_ms else "Invalid",
                          border=True)
                st.metric("Confirmed Triton", f"{winner_ms * 1000:.2f} µs", border=True)
                st.metric("Speedup vs PyTorch", f"{base_ms / winner_ms:.2f}×", border=True)
            st.json(winner["config"], expanded=False)
            st.download_button("Download raw study JSON", blob, STUDY_PATH.name, mime="application/json")

if tab_live.open:
    with tab_live:
        st.subheader("Measure a workload")
        st.caption("Runs Triton and PyTorch on the server’s CUDA GPU with identical inputs and timing settings.")
        names = list(WORKLOADS) + ["Custom shape"]
        name = st.selectbox("GEMM workload", names)
        default_shape = WORKLOADS.get(name, (256, 256, 256))
        with st.form("gemm_live"):
            dimensions = st.columns(3)
            shape = tuple(
                col.number_input(label, min_value=1, value=value, key=f"live_{name}_{label}",
                                 disabled=name != "Custom shape")
                for col, label, value in zip(dimensions, ("M · rows", "N · columns", "K · reduction"), default_shape)
            )
            strategy = st.selectbox("Search order", ["Grid", "Random"])
            budget = st.slider("Attempted configurations", 1, 25, 8)
            submitted = st.form_submit_button("Run CUDA benchmark", type="primary")
        if submitted:
            st.session_state.gemm_live_result = None
            bar = st.progress(0, text="Preparing GPU inputs and measuring PyTorch")
            try:
                st.session_state.gemm_live_result = live_search(
                    shape, budget, strategy,
                    lambda index, total: bar.progress(index / total, text=f"Measured {index}/{total} candidates"),
                )
            except CalledProcessError:
                st.error("The Triton host compiler failed. On Windows, launch the dashboard from an x64 Visual Studio developer shell.")
            except (RuntimeError, ValueError, OSError) as exc:
                st.error(f"CUDA benchmark stopped. {exc}")
            finally:
                bar.empty()

        result = st.session_state.gemm_live_result
        if result is not None:
            trials = result["trials"]
            shape = " × ".join(map(str, result["shape"]))
            st.caption(f"{result['metadata']['gpu']} · {shape} · {result['strategy']} · {result['search_seconds']:.2f} s search wall time")
            frame = pd.DataFrame([
                {"Trial": trial["trial"], **trial["config"],
                 "Search latency (µs)": trial.get("search", {}).get("median_ms", float("nan")) * 1000,
                 "Status": trial.get("error", "Passed FP64 check")}
                for trial in trials
            ])
            if result["winner_trial"] is None:
                st.warning("Every candidate failed validation or compilation.")
            else:
                winner = trials[result["winner_trial"] - 1]
                baseline = result["baseline"]["confirmation"]["median_ms"]
                confirmed = winner["confirmation"]["median_ms"]
                with st.container(horizontal=True):
                    st.metric("PyTorch", f"{baseline * 1000:.2f} µs", border=True)
                    st.metric("Confirmed Triton", f"{confirmed * 1000:.2f} µs", border=True)
                    st.metric("Speedup vs PyTorch", f"{baseline / confirmed:.2f}×", border=True)
                frame["Best search latency (µs)"] = frame["Search latency (µs)"].cummin().ffill()
                st.line_chart(frame, x="Trial", y="Best search latency (µs)")
                st.json(winner["config"], expanded=False)
            st.dataframe(frame, hide_index=True)
            st.download_button("Download live measurement JSON", json.dumps(result, indent=2),
                               "gemm_live.json", mime="application/json")


if tab_walkthrough.open:
    with tab_walkthrough:
        st.subheader("From workload shape to confirmed kernel")
        st.markdown(
            "The study starts with `M × N × K`. It generates tile configurations, "
            "checks each GPU output, and records a first timing pass. Grid, random, and XGBoost "
            "select winners from those observations. A second pass compares them against PyTorch."
        )
        st.code(
            "Model → Operators → Candidate kernels → Validation → Benchmarking → Search → Confirmation → Selective patching → End-to-end evaluation",
            language=None,
        )
        st.subheader("Original project modules")
        st.markdown(
            """
            | Module | Component | File | What It Does |
            | :--- | :--- | :--- | :--- |
            | **M1 & M2** | **AI Workload Analyzer** | `profiler/workload_analyzer.py` | Hooks into ResNet-18, MobileNetV2, and BERT-base to extract exact `(M, N, K)` shapes & PyTorch baseline latencies. |
            | **M3** | **Kernel & Search Space Generator** | `gpu_kernels/triton_gemm.py`, `triton_mem_ops.py`, `cuda_cpp_gemm.py` | Provides parameterized GEMM, Softmax, LayerNorm, and a CUDA C++ tiled GEMM reference. |
            | **M4** | **Multi-Strategy Autotuner** | `engine/search_algorithms.py` | Runs Grid Search, Random Search, Bayesian Optimization (Optuna TPE), and Hybrid ML-Guided Warm-Start. |
            | **M5** | **XGBoost Surrogate & DB** | `engine/predictor.py`, `db/knowledge_base.py` | Ranks configurations for unseen shapes using normalized relative throughput. The original runs are stored in SQLite. |
            | **M6** | **Correctness & Benchmarker** | `engine/benchmarker.py` | Validates numerical equivalence (`torch.allclose`) and measures median CUDA Event latency with 64 MB L2 cache flushing. |
            | **M7** | **Selective Model Patcher & UI** | `engine/model_patcher.py`, `dashboard/app.py` | Patches only layers exceeding the `1.12x` speedup threshold into live PyTorch models and visualizes all metrics. |
            ### Research Upgrades (Phase 1–4)
            | Upgrade | File | What It Adds |
            | :--- | :--- | :--- |
            | **Pairwise Neural Ranker** | `engine/neural_ranker.py` | PyTorch MLP trained with `nn.MarginRankingLoss` to rank top kernel configs for unseen shapes. |
            | **FlashAttention + CUDA Graphs** | `gpu_kernels/triton_flash_attn.py`, `engine/model_patcher.py` | SRAM-tiled `Q @ K^T -> Softmax -> V` kernel + `CUDAGraphWrapper` to eliminate Python launch overhead. |
            | **Multi-GPU Parallel Tuner** | `engine/multi_gpu_tuner.py` | `torch.multiprocessing` worker pool distributing trials across `0..N-1` GPUs with hardware metadata. |
            | **LoRA Fine-Tuning Bench** | `scripts/run_lora_finetune_bench.py` | Benchmarks real DL training throughput (`samples/sec`) and peak VRAM with tuned kernels. |
            """
        )
        if (ROOT / "results/figures/system_architecture.png").is_file():
            st.image(str(ROOT / "results/figures/system_architecture.png"), caption="PGC-CP-ACKT System Architecture", width="stretch")
def _get_db_data():
    if not DB_PATH.is_file():
        return None
    return load_history(DB_PATH, DB_PATH.stat().st_mtime_ns)


if tab_extract.open:
    with tab_extract:
        st.subheader("AI Model Workload Extraction")
        data = _get_db_data()
        df = data["extracted_workloads"] if data else pd.DataFrame()
        if df.empty:
            st.info("No extracted workloads yet. Run: `python -m scripts.run_workload_pipeline --extract-only`")
        else:
            if (df.get("simulation", 0) == 1).any():
                st.warning("Contains CPU simulation measurements (clearly labelled).")
            models_avail = sorted(df["model_name"].unique().tolist())
            sel_model = st.selectbox("Selected model", models_avail, key="extract_model")
            sub = df[df["model_name"] == sel_model].copy()
            c1, c2, c3 = st.columns(3)
            c1.metric("Unique operators", len(sub))
            c2.metric("Total op invocations", int(sub["frequency"].sum()))
            c3.metric("Weight provenance", str(sub["weight_provenance"].iloc[0]))
            sub["Shape (M×N×K)"] = sub.apply(lambda r: f"{r['M']}×{r['N']}×{r['K']}", axis=1)
            st.dataframe(
                sub[["operator_type", "layer_name", "Shape (M×N×K)", "dtype", "frequency",
                     "baseline_latency_ms", "peak_memory_mb", "simulation"]],
                hide_index=True, width="stretch",
            )


if tab_tune.open:
    with tab_tune:
        st.subheader("Multi-Operator Kernel Tuning")
        data = _get_db_data()
        df = data["tuning_trials"] if data else pd.DataFrame()
        if df.empty:
            st.info("No new pipeline tuning trials yet. Run: `python -m scripts.run_workload_pipeline --model bert`")
        else:
            if (df.get("simulation", 0) == 1).any():
                st.warning("Contains CPU simulation trials (no CUDA GPU active during run).")
            ops = sorted(df["operator_type"].unique().tolist())
            sel_op = st.selectbox("Current operator", ops, key="tune_op")
            sub = df[df["operator_type"] == sel_op].copy()
            wids = sorted(sub["workload_id"].unique().tolist())
            sel_wid = st.selectbox("Workload ID", wids, key="tune_wid")
            wsub = sub[sub["workload_id"] == sel_wid].sort_values("trial_index")
            valid_sub = wsub[wsub["validation_passed"] == 1]
            if not valid_sub.empty:
                best_row = valid_sub.loc[valid_sub["median_latency_ms"].idxmin()]
                c1, c2, c3 = st.columns(3)
                c1.metric("Best latency (ms)", f"{best_row['median_latency_ms']:.4f}")
                c2.metric("Best throughput", f"{best_row['throughput']:.2f}")
                c3.metric("Compile time (ms)", f"{best_row['compile_time_ms']:.1f}")
                st.json(json.loads(best_row["configuration_json"]), expanded=False)
                chart_df = valid_sub[["trial_index", "search_strategy", "median_latency_ms"]].copy()
                chart_df["best_so_far_ms"] = chart_df.groupby("search_strategy")["median_latency_ms"].cummin()
                st.line_chart(chart_df, x="trial_index", y="best_so_far_ms", color="search_strategy")
            st.dataframe(
                wsub[["trial_index", "search_strategy", "validation_passed", "median_latency_ms",
                      "p50_latency_ms", "p90_latency_ms", "p99_latency_ms", "throughput",
                      "compile_time_ms", "failure_reason"]],
                hide_index=True, width="stretch",
            )


if tab_search.open:
    with tab_search:
        st.subheader("Search Strategy Comparison")
        data = _get_db_data()
        df = data["tuning_trials"] if data else pd.DataFrame()
        if df.empty:
            st.info("Run `python -m scripts.run_workload_pipeline --strategy all` to compare Grid, Random, Bayesian, XGBoost, and Neural Ranker.")
        else:
            agg = (
                df.groupby(["operator_type", "search_strategy"], as_index=False)
                .agg(
                    trial_budget=("trial_index", "count"),
                    valid_trials=("validation_passed", "sum"),
                    best_latency_ms=("median_latency_ms", "min"),
                    best_throughput=("throughput", "max"),
                    search_wall_time_s=("search_wall_time_s", "max"),
                )
            )
            st.dataframe(agg, hide_index=True, width="stretch")


if tab_e2e.open:
    with tab_e2e:
        st.subheader("End-to-End Model Comparison")
        data = _get_db_data()
        df = data["end_to_end_benchmarks"] if data else pd.DataFrame()
        if df.empty:
            st.info("No end-to-end pipeline runs yet. Run `python -m scripts.run_workload_pipeline --all-models`.")
        else:
            if (df.get("simulation", 0) == 1).any():
                st.warning("Contains CPU simulation measurements (labelled simulation=1).")
            st.dataframe(
                df[["model_name", "weight_provenance", "baseline_total_latency_ms", "tuned_total_latency_ms",
                    "speedup", "tuned_throughput", "peak_gpu_memory_tuned_mb", "accuracy_tuned",
                    "operators_patched", "baseline_fallbacks", "simulation"]],
                hide_index=True, width="stretch",
            )


if tab_fallback.open:
    with tab_fallback:
        st.subheader("Operator Decision Trace & Fallback Policy")
        st.code(
            "Workload → Candidate configurations → Correctness → Kernel timing → Complete replacement timing → Model confirmation → Kept or rolled back → Final model result",
            language=None,
        )
        data = _get_db_data()
        df = data["selected_kernels"] if data else pd.DataFrame()
        if df.empty:
            st.info("No fallback decision records yet.")
        else:
            df_disp = df.copy()
            df_disp["Original implementation"] = "PyTorch / cuBLAS"
            df_disp["Decision"] = df_disp["selected_custom_kernel"].map(
                lambda v: "custom kernel selected" if int(v) == 1 else "PyTorch/cuBLAS fallback selected"
            )
            st.dataframe(
                df_disp[["operator_type", "layer_name", "M", "N", "K", "Original implementation", "Decision",
                         "decision_reason", "baseline_latency_ms", "custom_kernel_confirmed_latency_ms",
                         "custom_kernel_speedup", "selected_config_json"]],
                hide_index=True, width="stretch",
            )


if tab_hw.open:
    with tab_hw:
        st.subheader("Hardware Comparison & GPU Execution Geometry")
        data = _get_db_data()
        meta_df = data["experiment_metadata"] if data else pd.DataFrame()
        if meta_df.empty:
            st.info("No hardware metadata recorded yet.")
        else:
            st.dataframe(meta_df[["experiment_id", "mode", "multi_gpu_mode", "torch_version", "triton_version", "gpus_json"]],
                         hide_index=True, width="stretch")
        st.markdown("#### Analytical GEMM Execution Geometry & Roofline Estimator")
        st.caption("Logical blocks and operand buffering are analytical estimates; actual SM scheduling and DRAM bytes require hardware traces.")
        from engine.hardware_profiler import compute_roofline_metrics, estimate_gemm_geometry, profile_hardware
        hw_now = profile_hardware(0)
        geom = estimate_gemm_geometry(
            1024, 3072, 768,
            {"BLOCK_M": 128, "BLOCK_N": 64, "BLOCK_K": 32, "GROUP_M": 1, "num_warps": 8, "num_stages": 2},
            sm_count=max(hw_now.sm_count, 16),
        )
        roof = compute_roofline_metrics(geom["flops"], geom["tensor_traffic_bytes_estimate"], latency_ms=1.84)
        g1, g2, g3, g4 = st.columns(4)
        g1.metric("Logical Grid", f"{geom['grid_dims'][0]}×{geom['grid_dims'][1]}")
        g2.metric("Threads / Block", geom["threads_per_block"])
        g3.metric("K Iterations", geom["k_iterations"])
        g4.metric("Est. SMEM (KiB)", f"{geom['estimated_smem_bytes'] / 1024:.1f}")
        st.json({"hardware": hw_now.__dict__, "roofline_estimate": roof}, expanded=False)

        research_root = ROOT / "results" / "research"
        if research_root.is_dir():
            run_dirs = sorted([p.name for p in research_root.iterdir() if p.is_dir()])
            if run_dirs:
                st.subheader("Offline Research Study Artifacts")
                sel_run = st.selectbox("Inspect research run", run_dirs, key="res_run_sel")
                summary_json = research_root / sel_run / "analysis_summary.json"
                if summary_json.is_file():
                    st.json(json.loads(summary_json.read_text(encoding="utf-8")), expanded=True)


if tab_history.open:
    with tab_history:
        if not DB_PATH.is_file():
            st.info("The archived SQLite database is unavailable.")
            st.stop()
        data = _get_db_data()
        workloads_df, tuning_df, e2e_df = data["workloads"], data["tuning"], data["e2e"]
        valid_df = tuning_df[tuning_df["valid"] == 1].copy()
        if valid_df.empty:
            st.info("The archive has no valid tuning records.")
            st.stop()
        st.caption("Legacy database records from the original RTX 5060 Ti experiments. Timing protocols differ from the measured study.")
        st.subheader("1. Kernel Execution Latency Comparison (Baseline vs. Autotuned)")
        best_per_shape = (
            valid_df.groupby(["operator", "M", "N", "K"], as_index=False)
            .agg(tuned_ms=("latency_ms", "min"), max_tput=("throughput_metric", "max"))
        )
        base_per_shape = (
            workloads_df.groupby(["operator", "M", "N", "K"], as_index=False)
            .agg(baseline_ms=("baseline_latency_ms", "min"), base_tput=("baseline_throughput", "max"))
        )
        comp_df = pd.merge(base_per_shape, best_per_shape, on=["operator", "M", "N", "K"])
        comp_df["speedup"] = comp_df["baseline_ms"] / comp_df["tuned_ms"]
        comp_df["label"] = comp_df.apply(lambda r: f"{r['operator']}\n({r['M']}x{r['N']}x{r['K']})", axis=1)
        if not comp_df.empty:
            fig1, ax1 = plt.subplots(figsize=(10, 4))
            x = np.arange(len(comp_df))
            w = 0.36
            ax1.bar(x - w / 2, comp_df["baseline_ms"], width=w, label="PyTorch Baseline (ms)", color="#7f8c8d")
            ax1.bar(x + w / 2, comp_df["tuned_ms"], width=w, label="Autotuned Triton (ms)", color="#2ecc71")
            ax1.set_xticks(x)
            ax1.set_xticklabels(comp_df["label"], fontsize=8)
            ax1.set_ylabel("Median Latency (ms) — Lower is Better")
            ax1.legend()
            ax1.grid(axis="y", linestyle="--", alpha=0.4)
            st.pyplot(fig1)
            plt.close(fig1)
            st.dataframe(comp_df[["operator", "M", "N", "K", "baseline_ms", "tuned_ms", "speedup", "max_tput"]], width="stretch")
        st.divider()
        st.subheader("2. Search Strategy Convergence & Knowledge Reuse Comparison")
        gemm_valid = valid_df[valid_df["operator"] == "GEMM"].copy()
        shapes = gemm_valid[["M", "N", "K"]].drop_duplicates().to_records(index=False)
        shape_options = [f"{m}x{n}x{k}" for m, n, k in shapes]
        selected_shape = st.selectbox("Select GEMM Workload Shape (M x N x K):", shape_options, index=len(shape_options) - 1)
        sm, sn, sk = map(int, selected_shape.split("x"))
        sub = gemm_valid[(gemm_valid["M"] == sm) & (gemm_valid["N"] == sn) & (gemm_valid["K"] == sk)].copy()
        fig2, ax2 = plt.subplots(figsize=(9, 4))
        for strat, grp in sub.groupby("search_strategy"):
            grp_sorted = grp.sort_values("trial_index")
            best_so_far = grp_sorted["latency_ms"].cummin()
            ax2.plot(grp_sorted["trial_index"] + 1, best_so_far, marker="o", label=f"{strat} (best={best_so_far.min():.4f} ms)")
        ax2.set_xlabel("Tuning Trial Number")
        ax2.set_ylabel("Best Discovered Latency (ms)")
        ax2.set_title(f"Convergence Trajectory for GEMM ({selected_shape})")
        ax2.legend()
        ax2.grid(True, linestyle="--", alpha=0.4)
        st.pyplot(fig2)
        plt.close(fig2)
        if not e2e_df.empty:
            st.divider()
            st.subheader("3. End-to-End AI Model Inference Comparison")
            fig3, ax3 = plt.subplots(figsize=(8, 3.8))
            x_m = np.arange(len(e2e_df))
            ax3.bar(x_m - 0.18, e2e_df["baseline_e2e_ms"], width=0.35, label="Baseline PyTorch (ms)", color="#95a5a6")
            ax3.bar(x_m + 0.18, e2e_df["tuned_e2e_ms"], width=0.35, label="Patched Autotuned Model (ms)", color="#3498db")
            ax3.set_xticks(x_m)
            ax3.set_xticklabels(e2e_df["model_name"])
            ax3.set_ylabel("End-to-End Inference Latency (ms)")
            ax3.legend()
            ax3.grid(axis="y", linestyle="--", alpha=0.4)
            st.pyplot(fig3)
            plt.close(fig3)
            st.dataframe(e2e_df, width="stretch")
        st.divider()
        st.subheader("4. Full Tuning History Explorer (pgc_autotuner.db)")
        st.dataframe(tuning_df.head(200), width="stretch")
