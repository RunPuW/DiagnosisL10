#!/usr/bin/env python3
"""
run_distill64_search_sweep.py

Purpose
-------
Run the reviewer-critical search-depth ablation for the L10 distilled 64d
multi-vector index. The experiment checks whether the reported 64d score is
stable under deeper ANN candidate generation, rather than being an artifact of
one shallow nprobe / token-topk / max-cand setting.

Expected project layout
-----------------------
project_root/
  retrieve_l10.py
  index_distill_64/
  hotpotqa/queries.jsonl
  hotpotqa/qrels/test.tsv
  results/
  runs/
  logs/

Example
-------
python run_distill64_search_sweep.py --project-root . --dry-run
python run_distill64_search_sweep.py --project-root .

Default grid
------------
nprobe   = 128,256,512
tok_topk = 128,192,256
max_cand = 1024,2048

This is 18 runs. Use --minimal for a smaller reviewer-sanity grid.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


def parse_int_list(value: str) -> List[int]:
    return [int(x.strip()) for x in value.split(",") if x.strip()]


def read_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                print(f"[WARN] Could not parse JSON line in {path}: {line[:120]}")
    return rows


def get_nested(row: Dict[str, Any], keys: Sequence[str], default: Any = None) -> Any:
    cur: Any = row
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def metric(row: Dict[str, Any], name: str, default: Optional[float] = None) -> Optional[float]:
    # tolerate variants: ndcg@10, NDCG@10, nDCG@10
    metrics = row.get("metrics", {}) if isinstance(row.get("metrics"), dict) else {}
    candidates = [name, name.lower(), name.upper(), name.replace("ndcg", "nDCG"), name.replace("ndcg", "NDCG")]
    for c in candidates:
        if c in metrics:
            try:
                return float(metrics[c])
            except Exception:
                return default
    # Sometimes metrics are top-level.
    for c in candidates:
        if c in row:
            try:
                return float(row[c])
            except Exception:
                return default
    return default


def seconds(row: Dict[str, Any]) -> Optional[float]:
    for key in ["seconds", "time", "elapsed", "elapsed_seconds", "runtime_s"]:
        if key in row:
            try:
                return float(row[key])
            except Exception:
                pass
    return None


def existing_tags(paths: Iterable[Path]) -> set[str]:
    tags: set[str] = set()
    for path in paths:
        for row in read_jsonl(path):
            tag = row.get("tag") or get_nested(row, ["config", "tag"])
            if tag:
                tags.add(str(tag))
    return tags


def build_grid(args: argparse.Namespace) -> List[Tuple[int, int, int]]:
    if args.minimal:
        # Minimal reviewer-sanity grid: baseline, lower, higher, and max-cand check.
        return [
            (128, 128, 1024),
            (256, 192, 1024),
            (512, 256, 1024),
            (256, 192, 2048),
            (512, 256, 2048),
        ]
    nprobes = parse_int_list(args.nprobes)
    tok_topks = parse_int_list(args.tok_topks)
    max_cands = parse_int_list(args.max_cands)
    return [(np_, tk, mc) for np_ in nprobes for tk in tok_topks for mc in max_cands]


def check_required_files(root: Path, args: argparse.Namespace) -> None:
    required = [
        root / args.retrieve_script,
        root / args.index_dir,
        root / args.queries,
        root / args.qrels,
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required paths:\n  " + "\n  ".join(missing))


def run_one(root: Path, args: argparse.Namespace, nprobe: int, tok_topk: int, max_cand: int) -> int:
    tag = args.tag_template.format(nprobe=nprobe, tok_topk=tok_topk, max_cand=max_cand)
    log_dir = root / args.log_dir
    log_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = log_dir / f"{tag}_{ts}.log"

    cmd = [
        args.python or sys.executable,
        str(root / args.retrieve_script),
        "--index-dir", str(root / args.index_dir),
        "--queries", str(root / args.queries),
        "--qrels", str(root / args.qrels),
        "--model", args.model,
        "--pq-m", str(args.pq_m),
        "--nprobe", str(nprobe),
        "--tok-topk", str(tok_topk),
        "--max-cand", str(max_cand),
        "--tag", tag,
        "--results", str(root / args.results_out),
    ]

    print("\n[RUN]", tag)
    print("      ", " ".join(shlex.quote(x) for x in cmd))
    if args.dry_run:
        return 0

    with log_path.open("w", encoding="utf-8") as log_f:
        log_f.write("CMD: " + " ".join(shlex.quote(x) for x in cmd) + "\n\n")
        log_f.flush()
        proc = subprocess.run(cmd, cwd=str(root), stdout=log_f, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        print(f"[ERROR] {tag} failed, see {log_path}")
    else:
        print(f"[OK] {tag}, log={log_path}")
    return proc.returncode


def write_summary(root: Path, args: argparse.Namespace, planned_tags: Sequence[str]) -> Path:
    rows = read_jsonl(root / args.results_out)
    # Include original results.jsonl too, because baseline d64 may already be there.
    if (root / "results" / "results.jsonl") != (root / args.results_out):
        rows.extend(read_jsonl(root / "results" / "results.jsonl"))

    # Keep the best/latest row per tag.
    by_tag: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        tag = row.get("tag") or get_nested(row, ["config", "tag"])
        if tag in planned_tags or str(tag).startswith(args.tag_prefix):
            by_tag[str(tag)] = row

    out_path = root / args.summary_out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["tag", "proj_dim", "pq_m", "nprobe", "tok_topk", "max_cand", "ndcg@10", "recall@10", "recall@100", "recall@1000", "seconds"])
        for tag in sorted(by_tag):
            row = by_tag[tag]
            cfg = row.get("config", {}) if isinstance(row.get("config"), dict) else {}
            writer.writerow([
                tag,
                cfg.get("proj_dim", 64),
                cfg.get("pq_m", args.pq_m),
                cfg.get("nprobe", ""),
                cfg.get("tok_topk", cfg.get("tok-topk", "")),
                cfg.get("max_cand", cfg.get("max-cand", "")),
                metric(row, "ndcg@10", ""),
                metric(row, "recall@10", ""),
                metric(row, "recall@100", ""),
                metric(row, "recall@1000", ""),
                seconds(row) if seconds(row) is not None else "",
            ])
    print(f"\n[OK] summary written to {out_path}")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run distilled-64d search-depth ablation.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--retrieve-script", default="retrieve_l10.py")
    parser.add_argument("--index-dir", default="index_distill_64")
    parser.add_argument("--queries", default=os.path.join("hotpotqa", "queries.jsonl"))
    parser.add_argument("--qrels", default=os.path.join("hotpotqa", "qrels", "test.tsv"))
    parser.add_argument("--model", default="bge-base-en-v1.5")
    parser.add_argument("--python", default="", help="Python interpreter for subprocesses (default: sys.executable)")
    parser.add_argument("--pq-m", type=int, default=32, help="64d index normally uses pq-m=32.")
    parser.add_argument("--nprobes", default="128,256,512")
    parser.add_argument("--tok-topks", default="128,192,256")
    parser.add_argument("--max-cands", default="1024,2048")
    parser.add_argument("--minimal", action="store_true", help="Run a smaller reviewer-sanity grid instead of full 18-run grid.")
    parser.add_argument("--results-out", default=os.path.join("results", "distill64_search_sweep.jsonl"))
    parser.add_argument("--summary-out", default=os.path.join("results", "distill64_search_sweep_summary.csv"))
    parser.add_argument("--log-dir", default="logs")
    parser.add_argument("--tag-prefix", default="d64_sweep")
    parser.add_argument("--tag-template", default="d64_sweep_np{nprobe}_tk{tok_topk}_mc{max_cand}")
    parser.add_argument("--resume", action="store_true", help="Skip tags already found in results files.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    check_required_files(root, args)
    (root / "results").mkdir(exist_ok=True)
    (root / "runs").mkdir(exist_ok=True)
    (root / args.log_dir).mkdir(exist_ok=True)

    grid = build_grid(args)
    planned_tags = [args.tag_template.format(nprobe=np_, tok_topk=tk, max_cand=mc) for np_, tk, mc in grid]
    done = existing_tags([root / args.results_out, root / "results" / "results.jsonl"])

    print("=" * 80)
    print("DISTILLED 64D SEARCH-DEPTH SWEEP")
    print("Project root:", root)
    print("Runs planned:", len(grid))
    print("Grid:", grid)
    print("=" * 80)

    failures = 0
    for nprobe, tok_topk, max_cand in grid:
        tag = args.tag_template.format(nprobe=nprobe, tok_topk=tok_topk, max_cand=max_cand)
        if args.resume and tag in done:
            print(f"[SKIP] {tag} already in results")
            continue
        rc = run_one(root, args, nprobe, tok_topk, max_cand)
        failures += int(rc != 0)

    write_summary(root, args, planned_tags)
    if failures:
        raise SystemExit(f"Finished with {failures} failed runs")
    print("[DONE]")


if __name__ == "__main__":
    main()
