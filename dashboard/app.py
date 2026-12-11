import sqlite3
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(page_title="PGC CUDA Kernel Autotuner Dashboard", layout="wide")
st.title("Automatic CUDA Kernel Tuning for AI Workloads — Dashboard")

conn = sqlite3.connect("pgc_autotuner.db")

workloads_df = pd.read_sql_query("SELECT * FROM model_workloads", conn)
tuning_df = pd.read_sql_query("SELECT * FROM tuning_records", conn)
e2e_exists = conn.execute(
    "SELECT name FROM sqlite_master WHERE type='table' AND name='e2e_benchmarks'"
).fetchone()
e2e_df = pd.read_sql_query("SELECT * FROM e2e_benchmarks", conn) if e2e_exists else pd.DataFrame()

if tuning_df.empty:
    st.warning("No tuning records found in pgc_autotuner.db yet.")
    st.stop()

gpu_name = tuning_df["gpu_name"].iloc[0]
cc = str(tuning_df["compute_capability"].iloc[0]).replace(".", "")
valid_df = tuning_df[tuning_df["valid"] == 1].copy()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Target GPU", f"{gpu_name} (sm_{cc})")
col2.metric("Total Tuning Trials", f"{len(tuning_df)}")
col3.metric("Valid Configurations", f"{len(valid_df)} ({100*len(valid_df)/len(tuning_df):.1f}%)")
col4.metric("Unique Shapes Tuned", f"{valid_df[['operator', 'M', 'N', 'K']].drop_duplicates().shape[0]}")

st.divider()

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
    ax1.bar(x - w/2, comp_df["baseline_ms"], width=w, label="PyTorch Baseline (ms)", color="#7f8c8d")
    ax1.bar(x + w/2, comp_df["tuned_ms"], width=w, label="Autotuned Triton (ms)", color="#2ecc71")
    ax1.set_xticks(x)
    ax1.set_xticklabels(comp_df["label"], fontsize=8)
    ax1.set_ylabel("Median Latency (ms) — Lower is Better")
    ax1.legend()
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    st.pyplot(fig1)
    st.dataframe(comp_df[["operator", "M", "N", "K", "baseline_ms", "tuned_ms", "speedup", "max_tput"]], use_container_width=True)

st.divider()

st.subheader("2. Search Strategy Convergence & Knowledge Reuse Comparison")
gemm_valid = valid_df[valid_df["operator"] == "GEMM"].copy()
shapes = gemm_valid[["M", "N", "K"]].drop_duplicates().to_records(index=False)
shape_options = [f"{m}x{n}x{k}" for m, n, k in shapes]
selected_shape = st.selectbox("Select GEMM Workload Shape (M x N x K):", shape_options, index=len(shape_options)-1)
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
    st.dataframe(e2e_df, use_container_width=True)
