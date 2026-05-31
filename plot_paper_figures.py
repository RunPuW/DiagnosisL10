#!/usr/bin/env python3
"""
plot_paper_figures.py

Generate paper-quality figures for the L10 token retrieval experiment.

Figures:
  1. Method-level performance comparison (bar chart, nDCG@10)
  2. Distilled dimension saturation curve
  3. Quality-cost Pareto (storage vs nDCG@10)
  4. Search-depth robustness (from E4 sweep)

Usage:
  python plot_paper_figures.py --project-root . --show
  python plot_paper_figures.py --project-root . --format pdf
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_results_jsonl(path: Path) -> List[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_sweep_summary(path: Path) -> List[dict]:
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append({k: (float(v) if k not in ("tag",) else v)
                         for k, v in row.items()})
    return rows


# ---------------------------------------------------------------------------
# Hardcoded baselines (always available)
# ---------------------------------------------------------------------------

BASELINES = {
    "L10 CLS": {"ndcg": 0.0031, "storage": 7.5, "dim": 768, "type": "single-vector"},
    "L12 CLS": {"ndcg": 0.7238, "storage": 7.5, "dim": 768, "type": "single-vector"},
}


# ---------------------------------------------------------------------------
# Figure 1: Method-level performance bar chart
# ---------------------------------------------------------------------------

def plot_method_comparison(methods: Dict[str, float], out_dir: Path,
                           show: bool = False, fmt: str = "png"):
    """
    Bar chart of nDCG@10 for each method.
    methods: {name: ndcg@10}
    """
    names = list(methods.keys())
    vals = [methods[n] for n in names]

    # sort by value descending
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    names = [names[i] for i in order]
    vals = [vals[i] for i in order]

    fig, ax = plt.subplots(figsize=(10, 5))

    # color scheme
    colors = []
    for n in names:
        if "L12" in n:
            colors.append("#2ecc71")  # green for upper bound
        elif "Distill" in n:
            colors.append("#3498db")  # blue for distilled
        elif "PCA" in n:
            colors.append("#e67e22")  # orange for PCA
        else:
            colors.append("#95a5a6")  # gray for others

    bars = ax.bar(range(len(names)), vals, color=colors, edgecolor="white",
                  linewidth=0.5, width=0.6)

    # add value labels on bars
    for bar, val in zip(bars, vals):
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y + 0.005,
                "{:.4f}".format(val), ha="center", va="bottom",
                fontsize=11, fontweight="bold")

    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha="right", fontsize=11)
    ax.set_ylabel("nDCG@10", fontsize=12)
    ax.set_ylim(0, max(vals) * 1.12)
    ax.set_title("L10 Token Retrieval: Method Comparison", fontsize=13,
                 fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    path = out_dir / "fig1_method_comparison.{}".format(fmt)
    fig.savefig(str(path), dpi=200, bbox_inches="tight")
    print("[OK] saved {}".format(path))
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 2: Dimension saturation curve
# ---------------------------------------------------------------------------

def plot_dimension_saturation(dims: Dict[int, float], out_dir: Path,
                               show: bool = False, fmt: str = "png"):
    """
    Line chart of nDCG@10 vs projection dimension for distilled models.
    dims: {dim: ndcg@10}
    """
    sorted_dims = sorted(dims.items())
    x = [d for d, _ in sorted_dims]
    y = [v for _, v in sorted_dims]

    fig, ax = plt.subplots(figsize=(7, 5))

    ax.plot(x, y, "o-", color="#3498db", linewidth=2.5, markersize=10,
            markerfacecolor="white", markeredgewidth=2.5, markeredgecolor="#3498db")

    # annotate deltas
    for i in range(1, len(x)):
        delta = y[i] - y[i - 1]
        mid_x = (x[i - 1] + x[i]) / 2
        mid_y = (y[i - 1] + y[i]) / 2
        sign = "+" if delta >= 0 else ""
        ax.annotate("{}{:.4f}".format(sign, delta),
                    xy=(mid_x, mid_y),
                    xytext=(0, 18), textcoords="offset points",
                    ha="center", fontsize=10, color="#e74c3c",
                    fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color="#e74c3c",
                                    lw=0.8, connectionstyle="arc3,rad=0"))

    # mark saturation region
    ax.axhspan(y[-1] - 0.002, y[-1] + 0.002, alpha=0.1, color="green")
    ax.text(x[0], y[-1] + 0.005, "saturation zone", fontsize=9,
            color="green", alpha=0.7)

    ax.set_xlabel("Projection Dimension", fontsize=12)
    ax.set_ylabel("nDCG@10", fontsize=12)
    ax.set_title("Dimension Saturation of Distilled L10 Token Embeddings",
                 fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(["{}d".format(d) for d in x], fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    path = out_dir / "fig2_dimension_saturation.{}".format(fmt)
    fig.savefig(str(path), dpi=200, bbox_inches="tight")
    print("[OK] saved {}".format(path))
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 3: Quality-cost Pareto
# ---------------------------------------------------------------------------

def plot_pareto(points: Dict[str, dict], out_dir: Path,
                show: bool = False, fmt: str = "png"):
    """
    Scatter plot: storage (GiB) vs nDCG@10.
    points: {name: {"storage": float, "ndcg": float, "type": str}}
    """
    fig, ax = plt.subplots(figsize=(8, 5.5))

    # plot each point
    for name, p in points.items():
        color = "#2ecc71" if "L12" in name else "#3498db" if "Distill" in name else "#e67e22"
        marker = "s" if "L12" in name else "o" if "Distill" in name else "^"
        ax.scatter(p["storage"], p["ndcg"], s=120, c=color, marker=marker,
                   edgecolors="black", linewidths=0.5, zorder=5)
        # annotate with smart offset
        offset_x = 1.5
        offset_y = 0.005
        if "192" in name:
            offset_y = -0.015
        elif "128" in name and "Distill" in name:
            offset_x = -6
        ax.annotate(name, xy=(p["storage"], p["ndcg"]),
                    xytext=(offset_x, offset_y), textcoords="offset points",
                    fontsize=9, fontweight="bold")

    # draw Pareto frontier
    frontier_pts = []
    for name, p in points.items():
        if "L10 CLS" in name:
            continue  # skip the near-zero point
        frontier_pts.append((p["storage"], p["ndcg"], name))
    frontier_pts.sort(key=lambda t: t[0])
    # keep only Pareto-optimal points (non-dominated)
    pareto = []
    max_ndcg = -1
    for s, n, name in frontier_pts:
        if n > max_ndcg:
            pareto.append((s, n, name))
            max_ndcg = n
    if len(pareto) > 1:
        ax.plot([p[0] for p in pareto], [p[1] for p in pareto],
                "--", color="gray", alpha=0.5, linewidth=1, zorder=1)

    ax.set_xlabel("Embedding Storage (GiB, token-level fp16 only)", fontsize=11)
    ax.set_ylabel("nDCG@10", fontsize=11)
    ax.set_title("Quality-Cost Pareto: L10 Token vs L12 CLS", fontsize=13,
                 fontweight="bold")
    ax.grid(True, alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # add note about storage
    ax.text(0.02, 0.02, "Note: token-level storage only; FAISS index overhead excluded",
            transform=ax.transAxes, fontsize=8, color="gray", style="italic")

    fig.tight_layout()
    path = out_dir / "fig3_pareto.{}".format(fmt)
    fig.savefig(str(path), dpi=200, bbox_inches="tight")
    print("[OK] saved {}".format(path))
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4: Search-depth robustness (from E4 sweep)
# ---------------------------------------------------------------------------

def plot_search_robustness(sweep_rows: List[dict], out_dir: Path,
                            show: bool = False, fmt: str = "png"):
    """
    Bar chart of nDCG@10 for different search-depth configs.
    """
    if not sweep_rows:
        print("[SKIP] no sweep data for Figure 4")
        return

    labels = []
    ndcgs = []
    for r in sweep_rows:
        label = "np{}\ntk{}\nmc{}".format(int(r["nprobe"]), int(r["tok_topk"]),
                                           int(r["max_cand"]))
        labels.append(label)
        ndcgs.append(r["ndcg@10"])

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.2), 5))

    colors = ["#3498db" for _ in labels]
    # highlight best
    best_idx = max(range(len(ndcgs)), key=lambda i: ndcgs[i])
    colors[best_idx] = "#2ecc71"

    bars = ax.bar(range(len(labels)), ndcgs, color=colors, edgecolor="white",
                  linewidth=0.5, width=0.6)

    for bar, val in zip(bars, ndcgs):
        y = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, y + 0.001,
                "{:.4f}".format(val), ha="center", va="bottom", fontsize=9)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("nDCG@10", fontsize=11)
    ax.set_title("Search-Depth Robustness: Distilled 64d", fontsize=13,
                 fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # add baseline reference
    baseline = 0.6499
    ax.axhline(y=baseline, color="#e74c3c", linestyle="--", linewidth=1,
               alpha=0.7, label="e2_distill_d64 baseline = {:.4f}".format(baseline))
    ax.legend(fontsize=9, loc="lower right")

    fig.tight_layout()
    path = out_dir / "fig4_search_robustness.{}".format(fmt)
    fig.savefig(str(path), dpi=200, bbox_inches="tight")
    print("[OK] saved {}".format(path))
    if show:
        plt.show()
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Generate paper figures.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--out-dir", default="figures")
    parser.add_argument("--format", default="png", choices=["png", "pdf", "svg"])
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load all available data
    results = load_results_jsonl(root / "results" / "results.jsonl")
    sweep = load_sweep_summary(root / "results" / "distill64_search_sweep_summary.csv")

    # Build method -> nDCG@10 from results.jsonl
    method_ndcg: Dict[str, float] = {}
    for r in results:
        tag = r.get("tag", "")
        cfg = r.get("config", {})
        m = r.get("metrics", {})
        ndcg = m.get("ndcg@10", 0.0)
        proj = cfg.get("proj_method", "")
        dim = cfg.get("proj_dim", 0)
        layer = cfg.get("layer", 0)

        if proj == "pca" and dim == 128:
            method_ndcg["PCA-128"] = max(method_ndcg.get("PCA-128", 0), ndcg)
        elif proj == "distill":
            method_ndcg["Distill-{}".format(dim)] = max(
                method_ndcg.get("Distill-{}".format(dim), 0), ndcg)
        elif "l12" in tag.lower() and "cls" in tag.lower():
            method_ndcg["L12 CLS"] = max(method_ndcg.get("L12 CLS", 0), ndcg)

    # Add hardcoded baselines
    for name, info in BASELINES.items():
        if name not in method_ndcg:
            method_ndcg[name] = info["ndcg"]

    # Storage estimates (GiB, token-level fp16 only)
    total_tokens = 349_061_162
    storage_estimates = {
        "L10 CLS": {"storage": 7.5, "ndcg": method_ndcg.get("L10 CLS", 0.0031), "type": "single-vector"},
        "L12 CLS": {"storage": 7.5, "ndcg": method_ndcg.get("L12 CLS", 0.7238), "type": "single-vector"},
    }
    for dim, ndcg_key in [(64, "Distill-64"), (128, "Distill-128"), (192, "Distill-192"),
                           (128, "PCA-128")]:
        if ndcg_key in method_ndcg:
            storage = total_tokens * dim * 2 / (1024 ** 3)
            storage_estimates[ndcg_key] = {
                "storage": storage,
                "ndcg": method_ndcg[ndcg_key],
                "type": "token-level",
            }

    # ---- Generate figures ----

    # Figure 1: Method comparison
    if method_ndcg:
        plot_method_comparison(method_ndcg, out_dir, show=args.show, fmt=args.format)
    else:
        print("[SKIP] no data for Figure 1")

    # Figure 2: Dimension saturation
    distill_dims = {}
    for name, val in method_ndcg.items():
        if name.startswith("Distill-"):
            try:
                d = int(name.split("-")[1])
                distill_dims[d] = val
            except ValueError:
                pass
    if distill_dims:
        plot_dimension_saturation(distill_dims, out_dir, show=args.show, fmt=args.format)
    else:
        print("[SKIP] no data for Figure 2")

    # Figure 3: Pareto
    if storage_estimates:
        plot_pareto(storage_estimates, out_dir, show=args.show, fmt=args.format)

    # Figure 4: Search-depth robustness
    if sweep:
        plot_search_robustness(sweep, out_dir, show=args.show, fmt=args.format)
    else:
        print("[SKIP] no sweep data for Figure 4 (run E4 first)")

    print("\n[DONE] all figures saved to {}".format(out_dir))


if __name__ == "__main__":
    main()
