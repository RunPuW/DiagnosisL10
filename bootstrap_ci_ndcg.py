#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
bootstrap_ci_ndcg.py

Purpose
-------
Compute paired bootstrap confidence intervals for per-query nDCG@10 deltas.

This script is for the final statistical check:
  1) Distill64 vs L12 CLS
  2) Distill64 vs Distill128
  3) Distill128 vs Distill192

Important
---------
A paired bootstrap requires per-query scores from both systems. Therefore:

- You CAN compute paired CI for Distill64 vs Distill128 because both run files exist.
- You CAN compute paired CI for Distill128 vs Distill192 because both run files exist.
- You CAN compute paired CI for Distill64 vs L12 CLS only if you provide the
  actual L12 run file corresponding to the L12 baseline you want to use.

If you only have an aggregate L12 value such as 0.7238, this script can report
the aggregate gap, but it cannot produce a valid paired confidence interval.
Do not fabricate per-query L12 values from an aggregate number.

Expected input paths
--------------------
hotpotqa/qrels/test.tsv
runs/e2_distill_d64.run.json
runs/e3_distill_128.run.json
runs/e2_distill_d192.run.json
optional: runs/l12_cls_flat.run.json

Run examples
------------
# Main run. Uses default run-file names. If L12 run is absent, L12 CI is skipped.
python bootstrap_ci_ndcg.py --project-root . --n-boot 10000 --seed 13

# Explicitly provide L12 run file.
python bootstrap_ci_ndcg.py --project-root . --l12-run runs/l12_cls_flat.run.json

# If you only want to record the fixed paper reference 0.7238 without CI:
python bootstrap_ci_ndcg.py --project-root . --fixed-l12-aggregate 0.7238

Outputs
-------
analysis/bootstrap_ci_summary.csv
analysis/bootstrap_ci_notes.json
analysis/per_query_ndcg_for_bootstrap.csv
"""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np


# -----------------------------
# Loaders
# -----------------------------

def load_run(path: Path) -> Dict[str, Dict[str, float]]:
    """Load run json: {qid: {docid: score, ...}}."""
    if not path.exists():
        raise FileNotFoundError(f"Missing run file: {path}")
    with path.open("r", encoding="utf-8") as f:
        obj = json.load(f)
    # Normalize scores to float and IDs to str.
    out = {}
    for qid, doc_scores in obj.items():
        out[str(qid)] = {str(did): float(score) for did, score in doc_scores.items()}
    return out


def load_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    """Read BEIR qrels TSV -> {qid: {docid: relevance}}."""
    if not path.exists():
        raise FileNotFoundError(f"Missing qrels file: {path}")
    qrels = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if len(parts) < 3:
                continue
            if parts[0].lower() in {"query-id", "qid", "query_id"}:
                continue
            qid, docid, rel = str(parts[0]), str(parts[1]), int(float(parts[2]))
            qrels.setdefault(qid, {})[docid] = rel
    return qrels


# -----------------------------
# Metrics
# -----------------------------

def dcg(gains: List[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def per_query_ndcg(run: Dict[str, Dict[str, float]],
                   qrels: Dict[str, Dict[str, int]],
                   k: int = 10) -> Dict[str, float]:
    """Compute per-query nDCG@k."""
    out = {}
    for qid, rels in qrels.items():
        ranked = sorted(run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
        ranked_docids = [docid for docid, _ in ranked[:k]]
        gains = [rels.get(docid, 0) for docid in ranked_docids]
        ideal = sorted([v for v in rels.values() if v > 0], reverse=True)[:k]
        idcg = dcg(ideal)
        out[qid] = dcg(gains) / idcg if idcg > 0 else 0.0
    return out


def paired_bootstrap_ci(a: np.ndarray,
                        b: np.ndarray,
                        n_boot: int,
                        seed: int,
                        alpha: float = 0.05) -> Dict[str, float]:
    """
    Paired bootstrap over queries.

    a, b: per-query metric arrays aligned by qid.
    Returns CI for mean(a - b).
    """
    if a.shape != b.shape:
        raise ValueError("a and b must have the same shape")
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    diffs = a - b
    obs = float(np.mean(diffs))

    boot = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot[i] = float(np.mean(diffs[idx]))

    lo = float(np.quantile(boot, alpha / 2))
    hi = float(np.quantile(boot, 1 - alpha / 2))

    # Two-sided bootstrap sign probability around zero.
    # This is a descriptive bootstrap p-like value, not a replacement for a full randomization test.
    p_le_zero = float(np.mean(boot <= 0.0))
    p_ge_zero = float(np.mean(boot >= 0.0))
    p_two_sided = min(1.0, 2.0 * min(p_le_zero, p_ge_zero))

    return {
        "n_queries": int(n),
        "mean_a": float(np.mean(a)),
        "mean_b": float(np.mean(b)),
        "delta_a_minus_b": obs,
        "ci_low": lo,
        "ci_high": hi,
        "bootstrap_p_two_sided_descriptive": p_two_sided,
        "contains_zero": bool(lo <= 0.0 <= hi),
        "win_rate_a": float(np.mean(diffs > 1e-12)),
        "win_rate_b": float(np.mean(diffs < -1e-12)),
        "tie_rate": float(np.mean(np.abs(diffs) <= 1e-12)),
        "std_delta_per_query": float(np.std(diffs, ddof=1)),
    }


# -----------------------------
# Writers
# -----------------------------

def write_csv(path: Path, rows: List[Dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})


def write_json(path: Path, obj: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


# -----------------------------
# Main
# -----------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project-root", default=".")
    ap.add_argument("--qrels", default="hotpotqa/qrels/test.tsv")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--fixed-l12-aggregate", type=float, default=None,
                    help="Optional fixed paper L12 aggregate, e.g. 0.7238. No paired CI is computed from this.")
    ap.add_argument("--distill64-run", default="runs/e2_distill_d64.run.json")
    ap.add_argument("--distill128-run", default="runs/e3_distill_128.run.json")
    ap.add_argument("--distill192-run", default="runs/e2_distill_d192.run.json")
    ap.add_argument("--l12-run", default="runs/l12_cls_flat.run.json")
    ap.add_argument("--out-dir", default="analysis")
    args = ap.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = root / args.out_dir
    qrels = load_qrels(root / args.qrels)
    qids = sorted(qrels.keys())

    methods = {
        "Distill64": root / args.distill64_run,
        "Distill128": root / args.distill128_run,
        "Distill192": root / args.distill192_run,
    }

    l12_path = root / args.l12_run
    if l12_path.exists():
        methods["L12_CLS_run"] = l12_path

    ndcg_by_method: Dict[str, Dict[str, float]] = {}
    missing = []
    for name, path in methods.items():
        if not path.exists():
            missing.append((name, str(path)))
            continue
        run = load_run(path)
        ndcg_by_method[name] = per_query_ndcg(run, qrels, k=args.k)

    # Save per-query table for auditability.
    per_query_rows = []
    for qid in qids:
        row = {"qid": qid}
        for name in sorted(ndcg_by_method.keys()):
            row[f"ndcg@{args.k}_{name}"] = f"{ndcg_by_method[name].get(qid, 0.0):.8f}"
        per_query_rows.append(row)

    per_query_fields = ["qid"] + [f"ndcg@{args.k}_{name}" for name in sorted(ndcg_by_method.keys())]
    write_csv(out_dir / "per_query_ndcg_for_bootstrap.csv", per_query_rows, per_query_fields)

    # Pairwise comparisons.
    requested_pairs = [
        ("Distill64", "L12_CLS_run"),
        ("Distill64", "Distill128"),
        ("Distill128", "Distill192"),
    ]

    summary_rows = []
    for a_name, b_name in requested_pairs:
        if a_name not in ndcg_by_method or b_name not in ndcg_by_method:
            continue

        a = np.array([ndcg_by_method[a_name].get(qid, 0.0) for qid in qids], dtype=np.float64)
        b = np.array([ndcg_by_method[b_name].get(qid, 0.0) for qid in qids], dtype=np.float64)

        stats = paired_bootstrap_ci(a, b, n_boot=args.n_boot, seed=args.seed)
        summary_rows.append({
            "comparison": f"{a_name} - {b_name}",
            "n_queries": stats["n_queries"],
            "mean_a": f"{stats['mean_a']:.6f}",
            "mean_b": f"{stats['mean_b']:.6f}",
            "delta_a_minus_b": f"{stats['delta_a_minus_b']:.6f}",
            "ci95_low": f"{stats['ci_low']:.6f}",
            "ci95_high": f"{stats['ci_high']:.6f}",
            "contains_zero": str(stats["contains_zero"]),
            "bootstrap_p_two_sided_descriptive": f"{stats['bootstrap_p_two_sided_descriptive']:.6f}",
            "win_rate_a": f"{stats['win_rate_a']:.6f}",
            "win_rate_b": f"{stats['win_rate_b']:.6f}",
            "tie_rate": f"{stats['tie_rate']:.6f}",
            "std_delta_per_query": f"{stats['std_delta_per_query']:.6f}",
        })

    # Aggregate fixed L12 reference row: not a valid paired CI.
    if args.fixed_l12_aggregate is not None and "Distill64" in ndcg_by_method:
        d64_mean = float(np.mean([ndcg_by_method["Distill64"].get(qid, 0.0) for qid in qids]))
        summary_rows.append({
            "comparison": f"Distill64 - L12_FIXED_AGGREGATE_{args.fixed_l12_aggregate:.4f}",
            "n_queries": len(qids),
            "mean_a": f"{d64_mean:.6f}",
            "mean_b": f"{args.fixed_l12_aggregate:.6f}",
            "delta_a_minus_b": f"{(d64_mean - args.fixed_l12_aggregate):.6f}",
            "ci95_low": "NA",
            "ci95_high": "NA",
            "contains_zero": "NA",
            "bootstrap_p_two_sided_descriptive": "NA",
            "win_rate_a": "NA",
            "win_rate_b": "NA",
            "tie_rate": "NA",
            "std_delta_per_query": "NA",
        })

    summary_fields = [
        "comparison", "n_queries", "mean_a", "mean_b", "delta_a_minus_b",
        "ci95_low", "ci95_high", "contains_zero",
        "bootstrap_p_two_sided_descriptive",
        "win_rate_a", "win_rate_b", "tie_rate", "std_delta_per_query",
    ]
    write_csv(out_dir / "bootstrap_ci_summary.csv", summary_rows, summary_fields)

    notes = {
        "method": "paired bootstrap over queries",
        "metric": f"nDCG@{args.k}",
        "n_boot": args.n_boot,
        "seed": args.seed,
        "important_warning": (
            "A paired bootstrap CI requires per-query scores from both systems. "
            "A fixed aggregate L12 value such as 0.7238 can be used in paper-facing main tables, "
            "but it cannot produce a valid paired CI unless the actual run file for that protocol is available."
        ),
        "missing_run_files": missing,
        "fixed_l12_aggregate": args.fixed_l12_aggregate,
        "interpretation_rule": (
            "If the 95% CI for a delta contains zero, do not claim a statistically reliable difference. "
            "For Distill64 vs Distill128, a CI crossing zero supports the claim that 64d is sufficient "
            "within the uncertainty of the evaluation."
        ),
    }
    write_json(out_dir / "bootstrap_ci_notes.json", notes)

    print("[OK] wrote:", out_dir / "bootstrap_ci_summary.csv")
    print("[OK] wrote:", out_dir / "per_query_ndcg_for_bootstrap.csv")
    print("[OK] wrote:", out_dir / "bootstrap_ci_notes.json")
    if missing:
        print("[WARN] missing run files:")
        for name, path in missing:
            print(f"  {name}: {path}")
    if args.fixed_l12_aggregate is not None:
        print("[NOTE] fixed L12 aggregate was recorded, but no paired CI was computed from it.")


if __name__ == "__main__":
    main()
