"""Render the measured policy and kernel comparisons for a slide or report."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.study.read_text(encoding="utf-8"))
    fig, (policy_ax, kernel_ax) = plt.subplots(1, 2, figsize=(12, 5.5), layout="constrained")

    for policy, color, marker in [
        ("Grid", "#64748b", "s"), ("Random", "#07836f", "o"), ("XGBoost LOSO", "#6d3c9d", "D")
    ]:
        rows = [r for r in report["summary"] if r["policy"] == policy]
        x = [r["budget"] for r in rows]
        y = [r["mean_regret_pct"] for r in rows]
        low, high = zip(*(r["bootstrap_95_pct"] for r in rows))
        policy_ax.plot(x, y, label=policy, marker=marker, color=color, linewidth=2)
        if all(bound is not None for bound in (*low, *high)):
            policy_ax.fill_between(x, low, high, color=color, alpha=0.1)

    policy_ax.set(title="Search efficiency", xlabel="Attempted configurations",
                  ylabel="Mean regret vs. measured panel best (%)", xticks=report["budgets"])
    policy_ax.set_ylim(bottom=0)
    policy_ax.legend(frameon=False)

    names, rates = [], []
    for panel in report["panels"]:
        winner = next(t for t in panel["trials"] if t["trial"] == panel["winner_trial"])
        names.append(panel["workload"])
        rates.append(panel["baseline"]["confirmation"]["median_ms"] / winner["confirmation"]["median_ms"])
    bars = kernel_ax.barh(names, rates, color=["#07836f" if rate >= 1 else "#64748b" for rate in rates])
    kernel_ax.bar_label(bars, labels=[f"{rate:.2f}×" for rate in rates], padding=5)
    kernel_ax.axvline(1, color="#334155", linestyle="--", linewidth=1)
    kernel_ax.set(title="Full-panel search winner", xlabel="Confirmed speedup vs. PyTorch",
                  xlim=(0, max(1, *rates) * 1.2))
    kernel_ax.invert_yaxis()
    for ax in (policy_ax, kernel_ax):
        ax.set_axisbelow(True)
        ax.grid(axis="y" if ax is policy_ax else "x", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    gpu = report["panels"][0]["metadata"]["gpu"].removeprefix("NVIDIA GeForce ")
    count = report["candidate_count"]
    fig.suptitle(f"FP16 GEMM autotuning on {gpu}\n{count} configurations per shape · warm CUDA Graph timing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
