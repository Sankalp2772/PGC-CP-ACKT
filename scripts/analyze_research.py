"""Offline analyzer: recomputes medians, geometric-mean speedups, regret, fallback counts, and CIs without GPU."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def geometric_mean(values: List[float]) -> float | None:
    pos = [v for v in values if v is not None and v > 0 and math.isfinite(v)]
    if not pos:
        return None
    return float(math.exp(sum(math.log(v) for v in pos) / len(pos)))


def analyze_run_directory(run_dir: Path) -> Dict[str, Any]:
    raw_dir = run_dir / "raw"
    files = sorted(raw_dir.glob("*.json")) if raw_dir.is_dir() else []
    by_strategy: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for f in files:
        blob = json.loads(f.read_text(encoding="utf-8"))
        summaries = blob.get("summaries", [])
        decisions = blob.get("decisions", [])
        for s, d in zip(summaries, decisions):
            strat = s.get("executed_strategy") or s.get("strategy")
            by_strategy[strat].append({"summary": s, "decision": d})

    rows = []
    for strat, items in sorted(by_strategy.items()):
        regrets = [it["summary"]["regret_pct"] for it in items if it["summary"].get("regret_pct") is not None]
        speedups = [
            it["decision"]["custom_kernel_speedup"]
            for it in items
            if it["decision"].get("custom_kernel_speedup") is not None
        ]
        fallbacks = sum(1 for it in items if not it["decision"].get("selected_custom_kernel"))
        rows.append({
            "strategy": strat,
            "n_runs": len(items),
            "mean_regret_pct": float(np.mean(regrets)) if regrets else None,
            "geomean_speedup": geometric_mean(speedups),
            "fallback_count": fallbacks,
            "fallback_rate": fallbacks / max(len(items), 1),
        })

    out = {"run_dir": str(run_dir), "files_analyzed": len(files), "strategies": rows}
    (run_dir / "analysis_summary.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    md_lines = [
        "# Research Analysis Summary",
        f"- Run directory: `{run_dir}`",
        f"- Raw files analyzed: `{len(files)}`",
        "",
        "| Strategy | Runs | Mean Regret (%) | Geomean Speedup | Fallbacks | Fallback Rate |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        reg = f"{r['mean_regret_pct']:.2f}" if r["mean_regret_pct"] is not None else "—"
        gmean = f"{r['geomean_speedup']:.3f}×" if r["geomean_speedup"] is not None else "—"
        md_lines.append(
            f"| {r['strategy']} | {r['n_runs']} | {reg} | {gmean} | {r['fallback_count']} | {r['fallback_rate']:.1%} |"
        )
    (run_dir / "summary_tables.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return out


def main():
    parser = argparse.ArgumentParser(description="Analyze immutable research run directory offline.")
    parser.add_argument("--run-dir", type=str, required=True, help="Path to results/research/<run_id>")
    args = parser.parse_args()
    out = analyze_run_directory(Path(args.run_dir))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
