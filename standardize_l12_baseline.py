#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
standardize_l12_baseline.py

Purpose
-------
Create paper-facing tables and figures using a fixed L12 CLS reference value
(NDCG@10 = 0.7238) while keeping query-level paired analysis methodologically
separate.

Why this script exists
----------------------
You currently have two L12 numbers:
  1) Historical / literature-aligned layer-wise audit reference: L12 CLS NDCG@10 = 0.7238
  2) Regenerated run-file paired-analysis protocol:              L12 CLS NDCG@10 = 0.6980

For paper main tables and high-level method comparison, use the fixed reference
0.7238 if that is the protocol you want to align with prior/literature reporting.

For query-level paired analysis, do NOT fake per-query values from an aggregate
0.7238. Paired analysis requires the actual per-query run that produced 0.7238.
If you do not have that run, report paired analysis only against the regenerated
L12 run, or label it explicitly as "regenerated L12 baseline".

Inputs expected
---------------
results/results.jsonl
Optional:
analysis/paired_summary.csv

Outputs
-------
paper_tables/main_results_l12ref07238.csv
paper_tables/dimension_saturation_l12ref07238.csv
paper_tables/search_robustness_l12ref07238.csv
paper_tables/baseline_notes_l12ref07238.json
paper_figures/fig_method_comparison_l12ref07238.png
paper_figures/fig_dimension_saturation_l12ref07238.png
paper_figures/fig_quality_cost_l12ref07238.png

Usage
-----
python standardize_l12_baseline.py --project-root . --l12-ndcg 0.7238
"""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from typing import Dict, Any, List, Optional


# -----------------------------
# I/O helpers
# -----------------------------

def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows = []
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def get_metric(row: Dict[str, Any], key: str, default: Optional[float] = None) -> Optional[float]:
    metrics = row.get("metrics", {})
    if key in metrics:
        return metrics[key]
    # tolerate alternate key styles
    variants = {
        "ndcg@10": ["NDCG@10", "ndcg10", "nDCG@10"],
        "recall@10": ["R@10", "recall10"],
        "recall@100": ["R@100", "recall100"],
        "recall@1000": ["R@1000", "recall1000"],
    }
    for k in variants.get(key, []):
        if k in metrics:
            return metrics[k]
    return default


def get_config(row: Dict[str, Any], key: str, default: Any = None) -> Any:
    return row.get("config", {}).get(key, default)


# -----------------------------
# Row normalization
# -----------------------------

def normalize_method_name(row: Dict[str, Any]) -> str:
    tag = row.get("tag", "")
    dim = get_config(row, "proj_dim", "")
    if "e1_" in tag or "PCA" in tag.upper():
        return f"PCA-{dim}"
    if "distill" in tag.lower():
        return f"Distill-{dim}"
    if "l12" in tag.lower():
        return "L12 CLS"
    return tag or "Unknown"


def select_best_runs(results: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """
    Keep only paper-facing best points:
      - PCA-128: best nDCG among PCA runs
      - Distill-64/128/192: best nDCG per dimension
    """
    best: Dict[str, Dict[str, Any]] = {}

    for r in results:
        tag = r.get("tag", "")
        ndcg = get_metric(r, "ndcg@10", -1)
        dim = get_config(r, "proj_dim", None)

        if "e1_" in tag:
            key = "PCA-128"
        elif "distill" in tag.lower() and dim is not None:
            key = f"Distill-{dim}"
        else:
            continue

        if key not in best or ndcg > get_metric(best[key], "ndcg@10", -1):
            best[key] = r

    return best


def token_storage_gib(total_tokens: int, dim: int, bytes_per_value: int = 2) -> float:
    return total_tokens * dim * bytes_per_value / (1024 ** 3)


def cls_storage_gib(total_docs: int, dim: int = 768, bytes_per_value: int = 2) -> float:
    return total_docs * dim * bytes_per_value / (1024 ** 3)


# -----------------------------
# Table generation
# -----------------------------

def build_main_table(
    best: Dict[str, Dict[str, Any]],
    l12_ndcg: float,
    l10_cls_ndcg: float,
    total_tokens: int,
    total_docs: int,
) -> List[Dict[str, Any]]:
    rows = []

    # L10 raw CLS historical reference
    rows.append({
        "method": "L10 CLS",
        "readout": "single-vector CLS",
        "dim": 768,
        "nprobe": "-",
        "tok_topk": "-",
        "max_cand": "-",
        "ndcg@10": f"{l10_cls_ndcg:.4f}",
        "recall@10": "-",
        "recall@100": "-",
        "recall@1000": "-",
        "storage_gib": f"{cls_storage_gib(total_docs):.1f}",
        "seconds": "-",
        "source": "historical layer-wise audit reference",
    })

    order = ["PCA-128", "Distill-64", "Distill-128", "Distill-192"]
    for key in order:
        if key not in best:
            continue
        r = best[key]
        dim = int(get_config(r, "proj_dim"))
        rows.append({
            "method": key,
            "readout": "token-level MaxSim",
            "dim": dim,
            "nprobe": get_config(r, "nprobe", "-"),
            "tok_topk": get_config(r, "tok_topk", get_config(r, "tok-topk", "-")),
            "max_cand": get_config(r, "max_cand", get_config(r, "max-cand", "-")),
            "ndcg@10": f"{get_metric(r, 'ndcg@10'):.4f}",
            "recall@10": f"{get_metric(r, 'recall@10', float('nan')):.4f}",
            "recall@100": f"{get_metric(r, 'recall@100', float('nan')):.4f}",
            "recall@1000": f"{get_metric(r, 'recall@1000', float('nan')):.4f}",
            "storage_gib": f"{token_storage_gib(total_tokens, dim):.1f}",
            "seconds": f"{r.get('seconds', '')}",
            "source": "current full-corpus approximate multi-vector run",
        })

    # L12 CLS fixed paper reference
    rows.append({
        "method": "L12 CLS",
        "readout": "single-vector CLS",
        "dim": 768,
        "nprobe": "-",
        "tok_topk": "-",
        "max_cand": "-",
        "ndcg@10": f"{l12_ndcg:.4f}",
        "recall@10": "-",
        "recall@100": "-",
        "recall@1000": "-",
        "storage_gib": f"{cls_storage_gib(total_docs):.1f}",
        "seconds": "-",
        "source": "fixed paper reference / literature-aligned baseline",
    })

    return rows


def build_dimension_table(
    best: Dict[str, Dict[str, Any]],
    l12_ndcg: float,
    total_tokens: int,
    total_docs: int,
) -> List[Dict[str, Any]]:
    rows = []

    d64 = best.get("Distill-64")
    if d64 is None:
        raise ValueError("Missing Distill-64 run in results.jsonl")

    ndcg64 = get_metric(d64, "ndcg@10")

    for dim in [64, 128, 192]:
        key = f"Distill-{dim}"
        if key not in best:
            continue
        r = best[key]
        ndcg = get_metric(r, "ndcg@10")
        rows.append({
            "method": "Distill",
            "dim": dim,
            "ndcg@10": f"{ndcg:.4f}",
            "delta_vs_64d": f"{(ndcg - ndcg64):+.4f}",
            "gap_to_l12_ref_0.7238": f"{(ndcg - l12_ndcg):+.4f}",
            "storage_gib": f"{token_storage_gib(total_tokens, dim):.1f}",
        })

    if "PCA-128" in best:
        r = best["PCA-128"]
        ndcg = get_metric(r, "ndcg@10")
        rows.append({
            "method": "PCA",
            "dim": 128,
            "ndcg@10": f"{ndcg:.4f}",
            "delta_vs_64d": f"{(ndcg - ndcg64):+.4f}",
            "gap_to_l12_ref_0.7238": f"{(ndcg - l12_ndcg):+.4f}",
            "storage_gib": f"{token_storage_gib(total_tokens, 128):.1f}",
        })

    rows.append({
        "method": "L12 CLS",
        "dim": 768,
        "ndcg@10": f"{l12_ndcg:.4f}",
        "delta_vs_64d": f"{(l12_ndcg - ndcg64):+.4f}",
        "gap_to_l12_ref_0.7238": "+0.0000",
        "storage_gib": f"{cls_storage_gib(total_docs):.1f}",
    })

    return rows


def build_search_robustness_table(
    sweep_path: Path,
    baseline_ndcg: float,
) -> List[Dict[str, Any]]:
    if not sweep_path.exists():
        return []

    rows = []
    for r in read_jsonl(sweep_path):
        ndcg = get_metric(r, "ndcg@10")
        rows.append({
            "nprobe": get_config(r, "nprobe", "-"),
            "tok_topk": get_config(r, "tok_topk", get_config(r, "tok-topk", "-")),
            "max_cand": get_config(r, "max_cand", get_config(r, "max-cand", "-")),
            "ndcg@10": f"{ndcg:.4f}",
            "delta_vs_main_64d": f"{(ndcg - baseline_ndcg):+.4f}",
            "recall@10": f"{get_metric(r, 'recall@10', float('nan')):.4f}",
            "recall@100": f"{get_metric(r, 'recall@100', float('nan')):.4f}",
            "recall@1000": f"{get_metric(r, 'recall@1000', float('nan')):.4f}",
            "seconds": r.get("seconds", ""),
            "tag": r.get("tag", ""),
        })
    return rows


# -----------------------------
# Figure generation
# -----------------------------

def make_figures(
    out_dir: Path,
    main_rows: List[Dict[str, Any]],
    dim_rows: List[Dict[str, Any]],
) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)

    # Figure 1: method comparison
    methods = [r["method"] for r in main_rows]
    ndcgs = [float(r["ndcg@10"]) for r in main_rows]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    x = list(range(len(methods)))
    bars = ax.bar(x, ndcgs)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=25, ha="right")
    ax.set_ylabel("nDCG@10")
    ax.set_title("Method Comparison with Fixed L12 CLS Reference (0.7238)")
    ax.set_ylim(0, max(ndcgs) + 0.08)
    ax.grid(axis="y", alpha=0.25)

    for bar, val in zip(bars, ndcgs):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.012, f"{val:.4f}",
                ha="center", va="bottom", fontsize=9)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_method_comparison_l12ref07238.png", dpi=200)
    plt.close(fig)

    # Figure 2: dimension saturation
    distill = [r for r in dim_rows if r["method"] == "Distill"]
    distill = sorted(distill, key=lambda r: int(r["dim"]))
    dims = [int(r["dim"]) for r in distill]
    y = [float(r["ndcg@10"]) for r in distill]

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    ax.plot(dims, y, marker="o", linewidth=2)
    ax.set_xticks(dims)
    ax.set_xlabel("Projection Dimension")
    ax.set_ylabel("nDCG@10")
    ax.set_title("Dimension Saturation of Distilled L10 Token Embeddings")
    ax.grid(True, alpha=0.25)

    # Compact annotations
    for d, val in zip(dims, y):
        ax.text(d, val + 0.0025, f"{val:.4f}", ha="center", fontsize=9)

    if len(dims) >= 3:
        ax.annotate("+0.0075", xy=(96, (y[0] + y[1]) / 2), ha="center", fontsize=9)
        ax.annotate("+0.0001", xy=(160, (y[1] + y[2]) / 2), ha="center", fontsize=9)

    ax.set_ylim(min(y) - 0.01, max(y) + 0.015)
    fig.tight_layout()
    fig.savefig(out_dir / "fig_dimension_saturation_l12ref07238.png", dpi=200)
    plt.close(fig)

    # Figure 3: quality-cost Pareto
    # Use only key rows to avoid label clutter.
    key_methods = ["PCA-128", "Distill-64", "Distill-128", "Distill-192", "L12 CLS"]
    rows = [r for r in main_rows if r["method"] in key_methods]
    rows = sorted(rows, key=lambda r: float(r["storage_gib"]))

    fig, ax = plt.subplots(figsize=(8.5, 5.0))
    for r in rows:
        stor = float(r["storage_gib"])
        val = float(r["ndcg@10"])
        method = r["method"]
        marker = "o" if "Distill" in method else ("s" if "PCA" in method else "^")
        ax.scatter(stor, val, s=90, marker=marker, edgecolors="black", linewidths=0.5)

    # Stagger labels manually
    offsets = {
        "L12 CLS": (8, 0),
        "PCA-128": (8, -14),
        "Distill-64": (8, 10),
        "Distill-128": (8, 5),
        "Distill-192": (8, -8),
    }
    for r in rows:
        stor = float(r["storage_gib"])
        val = float(r["ndcg@10"])
        dx, dy = offsets.get(r["method"], (8, 0))
        ax.annotate(f'{r["method"]}\n{val:.4f}', (stor, val),
                    textcoords="offset points", xytext=(dx, dy),
                    ha="left", fontsize=8)

    ax.set_xlabel("Embedding Storage Estimate (GiB)")
    ax.set_ylabel("nDCG@10")
    ax.set_title("Quality-Cost Trade-off with Fixed L12 CLS Reference")
    ax.grid(True, alpha=0.25)
    ax.set_ylim(0.42, 0.76)

    fig.tight_layout()
    fig.savefig(out_dir / "fig_quality_cost_l12ref07238.png", dpi=200)
    plt.close(fig)


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=".", help="Project root directory")
    ap.add_argument("--l12-ndcg", type=float, default=0.7238, help="Fixed L12 CLS NDCG@10 reference")
    ap.add_argument("--l10-cls-ndcg", type=float, default=0.0031, help="Fixed raw L10 CLS NDCG@10 reference")
    ap.add_argument("--total-docs", type=int, default=5233329, help="Number of corpus documents")
    ap.add_argument("--total-tokens", type=int, default=349061162, help="Number of indexed document tokens")
    ap.add_argument("--make-figures", action="store_true", help="Generate paper figures")
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    results_path = root / "results" / "results.jsonl"
    sweep_path = root / "results" / "distill64_search_sweep.jsonl"

    out_tables = root / "paper_tables"
    out_figs = root / "paper_figures"

    results = read_jsonl(results_path)
    best = select_best_runs(results)

    if "Distill-64" not in best:
        raise RuntimeError("Distill-64 not found. Check tags in results/results.jsonl.")

    main_rows = build_main_table(
        best=best,
        l12_ndcg=args.l12_ndcg,
        l10_cls_ndcg=args.l10_cls_ndcg,
        total_tokens=args.total_tokens,
        total_docs=args.total_docs,
    )
    write_csv(
        out_tables / "main_results_l12ref07238.csv",
        main_rows,
        [
            "method", "readout", "dim", "nprobe", "tok_topk", "max_cand",
            "ndcg@10", "recall@10", "recall@100", "recall@1000",
            "storage_gib", "seconds", "source",
        ],
    )

    dim_rows = build_dimension_table(
        best=best,
        l12_ndcg=args.l12_ndcg,
        total_tokens=args.total_tokens,
        total_docs=args.total_docs,
    )
    write_csv(
        out_tables / "dimension_saturation_l12ref07238.csv",
        dim_rows,
        ["method", "dim", "ndcg@10", "delta_vs_64d", "gap_to_l12_ref_0.7238", "storage_gib"],
    )

    baseline64 = get_metric(best["Distill-64"], "ndcg@10")
    search_rows = build_search_robustness_table(sweep_path, baseline64)
    if search_rows:
        write_csv(
            out_tables / "search_robustness_l12ref07238.csv",
            search_rows,
            [
                "nprobe", "tok_topk", "max_cand", "ndcg@10", "delta_vs_main_64d",
                "recall@10", "recall@100", "recall@1000", "seconds", "tag",
            ],
        )

    notes = {
        "fixed_l12_cls_ndcg@10": args.l12_ndcg,
        "fixed_l10_cls_ndcg@10": args.l10_cls_ndcg,
        "warning": (
            "This script fixes the aggregate L12 CLS reference for paper-facing summary tables. "
            "It does not fabricate per-query L12 scores. Query-level paired analysis requires "
            "the actual run file corresponding to the selected L12 baseline."
        ),
        "recommended_wording": (
            "L12 CLS is reported as 0.7238 following the layer-wise audit/literature-aligned "
            "reference protocol. Query-level paired analysis should be reported separately if it "
            "uses a regenerated L12 run with a different aggregate score."
        ),
    }
    write_json(out_tables / "baseline_notes_l12ref07238.json", notes)

    if args.make_figures:
        make_figures(out_figs, main_rows, dim_rows)

    print("[OK] Wrote paper-facing tables to:", out_tables)
    if search_rows:
        print("[OK] Wrote search robustness table.")
    else:
        print("[WARN] No distill64_search_sweep.jsonl found; skipped search robustness table.")
    if args.make_figures:
        print("[OK] Wrote figures to:", out_figs)
    print("[NOTE] L12 CLS fixed aggregate reference:", args.l12_ndcg)
    print("[NOTE] Per-query paired analysis still requires a matching L12 run file.")


if __name__ == "__main__":
    main()
