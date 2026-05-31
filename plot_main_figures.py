#!/usr/bin/env python3
"""
plot_main_figures.py - Generate paper-quality figures for L10 retrieval experiments.

Three figures:
  1. Method-level performance comparison (bar chart)
  2. Distilled dimension saturation curve
  3. Quality-cost Pareto (storage vs nDCG@10)

Usage:
  python plot_main_figures.py

Requires: matplotlib, numpy.
ASCII-only by design.
"""

import json
import os
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def load_experiment_results():
    """Load results from results.jsonl, keep only best per method."""
    results_path = os.path.join(ROOT, "results", "results.jsonl")
    results = []
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    results.append(json.loads(line))
    return results


def build_method_table(results):
    """Build a clean method table with hardcoded baselines + best runs.

    Returns list of dicts:
      {method, short, ndcg, storage_gib, dim, type, color}
    """
    # hardcoded baselines
    methods = [
        {
            "method": "L10 CLS",
            "short": "L10\nCLS",
            "ndcg": 0.0031,
            "storage_gib": 5.23e6 * 768 * 2 / (1024**3),  # ~7.5 GiB
            "dim": 768,
            "type": "single-vector",
            "color": "#8c564b",
        },
        {
            "method": "L12 CLS",
            "short": "L12\nCLS",
            "ndcg": 0.7238,
            "storage_gib": 5.23e6 * 768 * 2 / (1024**3),  # ~7.5 GiB
            "dim": 768,
            "type": "single-vector",
            "color": "#17becf",
        },
    ]

    # PCA: keep only the best run (highest nDCG@10)
    pca_tags = [r for r in results if "e1_" in r["tag"]]
    if pca_tags:
        pca_best = max(pca_tags, key=lambda r: r["metrics"]["ndcg@10"])
        d = pca_best["config"]["proj_dim"]
        total_tokens = 349061162
        methods.append({
            "method": "PCA-{}".format(d),
            "short": "PCA\n{}d".format(d),
            "ndcg": pca_best["metrics"]["ndcg@10"],
            "storage_gib": total_tokens * d * 2 / (1024**3),
            "dim": d,
            "type": "token-level",
            "color": "#d62728",
        })

    # Distill: keep only best run per dimension
    distill_tags = [r for r in results if "distill" in r["tag"]]
    distill_best = {}
    for r in distill_tags:
        d = r["config"]["proj_dim"]
        if d not in distill_best or r["metrics"]["ndcg@10"] > distill_best[d]["metrics"]["ndcg@10"]:
            distill_best[d] = r

    total_tokens = 349061162
    for d in sorted(distill_best.keys()):
        r = distill_best[d]
        methods.append({
            "method": "Distill-{}".format(d),
            "short": "Distill\n{}d".format(d),
            "ndcg": r["metrics"]["ndcg@10"],
            "storage_gib": total_tokens * d * 2 / (1024**3),
            "dim": d,
            "type": "token-level",
            "color": "#2ca02c",
        })

    return methods


# ---------------------------------------------------------------------------
# Figure 1: Method-level performance comparison (bar chart)
# ---------------------------------------------------------------------------

def fig1_method_comparison(methods, fig_dir):
    """Bar chart: nDCG@10 for each method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 5))

    # order: L10 CLS, PCA, Distill 64/128/192, L12 CLS
    order = ["L10 CLS", "PCA-128", "Distill-64", "Distill-128", "Distill-192", "L12 CLS"]
    method_map = {m["method"]: m for m in methods}
    ordered = [method_map[k] for k in order if k in method_map]

    x = np.arange(len(ordered))
    bar_colors = [m["color"] for m in ordered]
    bar_vals = [m["ndcg"] for m in ordered]

    bars = ax.bar(x, bar_vals, width=0.6, color=bar_colors, edgecolor="black",
                  linewidth=0.5, zorder=3)

    # annotate values on top of bars
    for bar, val in zip(bars, bar_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.008,
                "{:.4f}".format(val), ha="center", va="bottom", fontsize=11,
                fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m["short"] for m in ordered], fontsize=11)
    ax.set_ylabel("nDCG@10", fontsize=13)
    ax.set_title("Method-Level Performance: L10 Token-Level Retrieval", fontsize=14, pad=12)
    ax.set_ylim(0, 0.78)
    ax.grid(axis="y", alpha=0.3, zorder=0)

    # legend for method types
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="#8c564b", edgecolor="black", label="Single-vector (CLS)"),
        Patch(facecolor="#d62728", edgecolor="black", label="PCA token-level"),
        Patch(facecolor="#2ca02c", edgecolor="black", label="Distilled token-level"),
        Patch(facecolor="#17becf", edgecolor="black", label="L12 CLS (upper bound)"),
    ]
    ax.legend(handles=legend_elements, loc="upper left", fontsize=10, framealpha=0.9)

    fig.tight_layout()
    path = os.path.join(fig_dir, "fig1_method_comparison.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("[OK] {}".format(path))


# ---------------------------------------------------------------------------
# Figure 2: Distilled dimension saturation curve
# ---------------------------------------------------------------------------

def fig2_dimension_saturation(methods, fig_dir):
    """Line chart: nDCG@10 vs dimension for distilled methods only."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))

    # filter distilled token-level only
    distill = [m for m in methods if m["method"].startswith("Distill-")]
    distill.sort(key=lambda m: m["dim"])

    dims = [m["dim"] for m in distill]
    ndcgs = [m["ndcg"] for m in distill]

    ax.plot(dims, ndcgs, "-o", color="#2ca02c", linewidth=2.5, markersize=12,
            markeredgecolor="black", markeredgewidth=0.8, zorder=5)

    # annotate each point
    for m in distill:
        ax.annotate("{:.4f}".format(m["ndcg"]),
                     (m["dim"], m["ndcg"]),
                     textcoords="offset points", xytext=(0, 14),
                     ha="center", fontsize=11, fontweight="bold", color="#2ca02c")

    # annotate deltas between consecutive points
    for i in range(len(distill) - 1):
        d1, d2 = distill[i], distill[i + 1]
        delta = d2["ndcg"] - d1["ndcg"]
        mid_x = (d1["dim"] + d2["dim"]) / 2
        mid_y = (d1["ndcg"] + d2["ndcg"]) / 2
        ax.annotate("{}d->{}d: {:+.4f}".format(d1["dim"], d2["dim"], delta),
                     (mid_x, mid_y),
                     textcoords="offset points", xytext=(0, -22),
                     ha="center", fontsize=9, color="gray",
                     arrowprops=dict(arrowstyle="-", color="lightgray", lw=1))

    ax.set_xlabel("Projection Dimension", fontsize=13)
    ax.set_ylabel("nDCG@10", fontsize=13)
    ax.set_title("Dimension Saturation of Distilled L10 Token Embeddings", fontsize=14, pad=12)
    ax.set_xticks(dims)
    ax.set_ylim(0.640, 0.665)
    ax.grid(True, alpha=0.3)

    # highlight 64d as sweet spot
    ax.axvline(x=64, color="orange", linestyle="--", alpha=0.5, linewidth=1.5)
    ax.annotate("sweet spot\n(64d)", (64, distill[0]["ndcg"]),
                 textcoords="offset points", xytext=(-50, -30),
                 fontsize=10, color="orange",
                 arrowprops=dict(arrowstyle="->", color="orange", lw=1.5))

    fig.tight_layout()
    path = os.path.join(fig_dir, "fig2_dimension_saturation.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("[OK] {}".format(path))


# ---------------------------------------------------------------------------
# Figure 3: Quality-cost Pareto
# ---------------------------------------------------------------------------

def fig3_pareto(methods, fig_dir):
    """Scatter: storage (GiB) vs nDCG@10. Only key methods, no clutter."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 6))

    # plot each method as a point
    for m in methods:
        ax.scatter(m["storage_gib"], m["ndcg"], s=180, c=m["color"],
                    marker="o" if m["type"] == "token-level" else "s",
                    edgecolors="black", linewidths=0.8, zorder=5)

    # annotate: only key points to avoid clutter
    key_labels = {"L10 CLS", "L12 CLS", "PCA-128", "Distill-64", "Distill-192"}
    for m in methods:
        if m["method"] in key_labels:
            # offset strategy: avoid overlap
            if m["method"] == "L10 CLS":
                offset = (12, -18)
            elif m["method"] == "L12 CLS":
                offset = (12, 10)
            elif m["method"] == "PCA-128":
                offset = (12, -18)
            elif m["method"] == "Distill-64":
                offset = (12, 12)
            elif m["method"] == "Distill-192":
                offset = (-12, 12)
                ha = "right"
            else:
                offset = (12, 0)

            ha = "left" if offset[0] > 0 else "right"
            ax.annotate("{}\nnDCG={:.4f}".format(m["method"], m["ndcg"]),
                         (m["storage_gib"], m["ndcg"]),
                         textcoords="offset points", xytext=offset,
                         ha=ha, fontsize=9,
                         arrowprops=dict(arrowstyle="-", color="gray", alpha=0.5))

    # draw Pareto frontier (token-level methods only)
    token_methods = [m for m in methods if m["type"] == "token-level"]
    token_methods.sort(key=lambda m: m["storage_gib"])
    frontier = []
    best_ndcg = -1
    for m in token_methods:
        if m["ndcg"] > best_ndcg:
            frontier.append(m)
            best_ndcg = m["ndcg"]
    if len(frontier) > 1:
        ax.plot([m["storage_gib"] for m in frontier], [m["ndcg"] for m in frontier],
                "--", color="gray", alpha=0.4, linewidth=1.5, label="Pareto frontier")
        ax.legend(fontsize=10, loc="lower right")

    # add note about L12 CLS being single-vector
    ax.annotate("Note: L12 CLS is single-vector (flat index),\n"
                "not directly comparable to token-level IVFPQ.",
                xy=(0.98, 0.02), xycoords="axes fraction",
                ha="right", va="bottom", fontsize=8, color="gray",
                style="italic")

    ax.set_xlabel("Token Embedding Storage (GiB)", fontsize=13)
    ax.set_ylabel("nDCG@10", fontsize=13)
    ax.set_title("Quality-Cost Pareto: L10 Token-Level Retrieval", fontsize=14, pad=12)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(fig_dir, "fig3_pareto.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("[OK] {}".format(path))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=" * 60)
    print("GENERATING PAPER FIGURES")
    print("=" * 60)

    fig_dir = os.path.join(ROOT, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    # load and build data
    results = load_experiment_results()
    methods = build_method_table(results)

    print("\nMethods in table:")
    for m in methods:
        print("  {:<14s}  nDCG={:.4f}  storage={:.1f} GiB".format(
            m["method"], m["ndcg"], m["storage_gib"]))

    # generate figures
    print()
    fig1_method_comparison(methods, fig_dir)
    fig2_dimension_saturation(methods, fig_dir)
    fig3_pareto(methods, fig_dir)

    print("\n[OK] all figures saved to {}/".format(fig_dir))


if __name__ == "__main__":
    main()
