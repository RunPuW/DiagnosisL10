#!/usr/bin/env python3
"""
run_all_experiments.py

Run E4 (distill-64 search sweep) -> E5 (L12 CLS baseline) -> E6 (paired analysis)
sequentially. Each step is skipped if already completed.

Usage:
  python run_all_experiments.py --project-root . --dry-run
  python run_all_experiments.py --project-root .
  python run_all_experiments.py --project-root . --gpu-index   # GPU FAISS for E5
  python run_all_experiments.py --project-root . --skip-e4     # if E4 already done
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def log(msg: str) -> None:
    print("[{}] {}".format(time.strftime("%H:%M:%S"), msg), flush=True)


def run_cmd(cmd: list[str], desc: str, timeout: int = 0) -> int:
    log("START: {}".format(desc))
    log("CMD: {}".format(" ".join(cmd)))
    t0 = time.time()
    try:
        proc = subprocess.run(cmd, timeout=timeout if timeout else None)
        elapsed = time.time() - t0
        if proc.returncode == 0:
            log("DONE: {} ({:.0f}s)".format(desc, elapsed))
        else:
            log("FAIL: {} (exit={}, {:.0f}s)".format(desc, proc.returncode, elapsed))
        return proc.returncode
    except subprocess.TimeoutExpired:
        log("TIMEOUT: {} ({}s)".format(desc, timeout))
        return -1


def check_e4_done(root: Path) -> bool:
    summary = root / "results" / "distill64_search_sweep_summary.csv"
    if not summary.exists():
        return False
    with summary.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return len(rows) >= 5  # minimal = 5 configs


def check_e5_done(root: Path) -> bool:
    run_path = root / "runs" / "l12_cls_flat.run.json"
    return run_path.exists() and run_path.stat().st_size > 1000


def check_e6_done(root: Path) -> bool:
    summary = root / "analysis" / "paired_summary.csv"
    return summary.exists() and summary.stat().st_size > 100


def main():
    parser = argparse.ArgumentParser(
        description="Run E4 -> E5 -> E6 experiment pipeline.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--skip-e4", action="store_true",
                        help="Skip E4 if already done")
    parser.add_argument("--skip-e5", action="store_true",
                        help="Skip E5 if already done")
    parser.add_argument("--gpu-index", action="store_true",
                        help="Use GPU FAISS for E5 flat index")
    parser.add_argument("--compare", default="distill64:L12_CLS",
                        help="Comparison pair for E6")
    parser.add_argument("--timeout-e4", type=int, default=14400,  # 4h
                        help="Timeout for E4 in seconds")
    parser.add_argument("--timeout-e5", type=int, default=28800,  # 8h
                        help="Timeout for E5 in seconds")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    py = args.python

    print("=" * 70)
    print("EXPERIMENT PIPELINE: E4 -> E5 -> E6")
    print("Project root : {}".format(root))
    print("Python       : {}".format(py))
    print("=" * 70)

    if args.dry_run:
        e4_done = check_e4_done(root)
        e5_done = check_e5_done(root)
        e6_done = check_e6_done(root)
        print("[DRY-RUN] E4 (search sweep)  : {}".format("DONE" if e4_done else "PENDING"))
        print("[DRY-RUN] E5 (L12 CLS run)   : {}".format("DONE" if e5_done else "PENDING"))
        print("[DRY-RUN] E6 (paired analysis): {}".format("DONE" if e6_done else "PENDING"))
        if not e4_done:
            print("[DRY-RUN] Will run: E4 minimal sweep (5 configs)")
        if not e5_done:
            print("[DRY-RUN] Will run: E5 L12 CLS encoding + flat index + retrieval")
        if not e6_done:
            print("[DRY-RUN] Will run: E6 paired analysis")
        return

    # ---- E4: Search depth sweep ----
    if args.skip_e4 or check_e4_done(root):
        log("[SKIP] E4 already done")
    else:
        rc = run_cmd(
            [py, "run_distill64_search_sweep.py",
             "--project-root", str(root),
             "--minimal", "--resume"],
            "E4: distill-64 search-depth sweep (minimal)",
            timeout=args.timeout_e4,
        )
        if rc != 0:
            log("[WARN] E4 failed or timed out (rc={}). Continuing to E5.".format(rc))

    # ---- E5: L12 CLS baseline ----
    if args.skip_e5 or check_e5_done(root):
        log("[SKIP] E5 already done")
    else:
        e5_cmd = [
            py, "generate_l12_cls_run.py",
            "--project-root", str(root),
            "--resume",
        ]
        if args.gpu_index:
            e5_cmd.append("--gpu-index")
        rc = run_cmd(e5_cmd, "E5: L12 CLS full-corpus baseline",
                     timeout=args.timeout_e5)
        if rc != 0:
            log("[WARN] E5 failed (rc={}). E6 will skip L12_CLS comparison.".format(rc))

    # ---- E6: Paired analysis ----
    if check_e6_done(root):
        log("[SKIP] E6 already done")
    else:
        if not check_e5_done(root):
            log("[WARN] E5 not done; E6 will use available runs only")
        e6_cmd = [
            py, "query_level_paired_analysis.py",
            "--project-root", str(root),
        ]
        if args.compare:
            e6_cmd.extend(["--compare", args.compare])
        rc = run_cmd(e6_cmd, "E6: query-level paired analysis")
        if rc != 0:
            log("[FAIL] E6 failed (rc={})".format(rc))

    # ---- Summary ----
    print()
    log("Pipeline complete. Results:")
    e4 = root / "results" / "distill64_search_sweep_summary.csv"
    e5_run = root / "runs" / "l12_cls_flat.run.json"
    e6_sum = root / "analysis" / "paired_summary.csv"
    log("  E4: {}".format(e4 if e4.exists() else "MISSING"))
    log("  E5: {}".format(e5_run if e5_run.exists() else "MISSING"))
    log("  E6: {}".format(e6_sum if e6_sum.exists() else "MISSING"))


if __name__ == "__main__":
    main()
