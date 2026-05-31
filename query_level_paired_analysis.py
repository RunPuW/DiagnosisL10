#!/usr/bin/env python3
"""
query_level_paired_analysis.py

Purpose
-------
Explain where L10 distilled token retrieval succeeds or fails compared with
L12 CLS or other L10 distilled dimensions. This turns a single average score
into a mechanism-level boundary analysis.

Main outputs
------------
analysis/query_level_scores.csv
analysis/paired_summary.csv
analysis/top_cases_<A>_vs_<B>.csv
analysis/category_thresholds.json

Default comparisons
-------------------
- distill64 vs L12_CLS if runs/l12_cls_flat.run.json exists
- otherwise distill64 vs distill128

Categories
----------
1. entity_heavy: heuristic proper-noun / acronym count from the query.
2. multi_hop_bridge_proxy: qrels contain >=2 relevant passages. For HotpotQA
   this is usually true, so it is a sanity category rather than a strong split.
3. lexical_overlap_high: query content tokens overlap strongly with relevant docs.
4. lexical_gap_high: query content tokens overlap weakly with relevant docs.
5. bridge_gap_proxy: multi-hop query plus lexical_gap_high.

The lexical categories require scanning corpus.jsonl once, but only store the
texts of qrel-positive documents.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

STOPWORDS = {
    "a", "an", "the", "of", "in", "on", "for", "to", "from", "by", "with", "and", "or", "but",
    "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "which", "what",
    "who", "whom", "whose", "when", "where", "why", "how", "this", "that", "these", "those",
    "as", "at", "into", "over", "under", "between", "among", "than", "then", "also", "both",
    "their", "his", "her", "its", "it", "they", "them", "he", "she", "we", "you", "i", "there",
    "have", "has", "had", "can", "could", "would", "should", "may", "might", "will", "shall",
}
QUESTION_WORDS = {"What", "Which", "Who", "Whom", "Whose", "When", "Where", "Why", "How", "Is", "Are", "Was", "Were", "Did", "Does", "Do"}


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_run(path: Path) -> Dict[str, Dict[str, float]]:
    """Load either {qid:{docid:score}} or a list of run records."""
    obj = load_json(path)
    if isinstance(obj, dict):
        out: Dict[str, Dict[str, float]] = {}
        for qid, docs in obj.items():
            if isinstance(docs, dict):
                out[str(qid)] = {str(d): float(s) for d, s in docs.items()}
            elif isinstance(docs, list):
                tmp: Dict[str, float] = {}
                for item in docs:
                    if isinstance(item, dict):
                        did = item.get("docid") or item.get("pid") or item.get("corpus_id") or item.get("_id")
                        score = item.get("score", item.get("value", 0.0))
                        if did is not None:
                            tmp[str(did)] = float(score)
                out[str(qid)] = tmp
        return out
    if isinstance(obj, list):
        out = defaultdict(dict)
        for item in obj:
            if not isinstance(item, dict):
                continue
            qid = item.get("qid") or item.get("query_id")
            did = item.get("docid") or item.get("pid") or item.get("corpus_id")
            score = item.get("score", 0.0)
            if qid is not None and did is not None:
                out[str(qid)][str(did)] = float(score)
        return dict(out)
    raise ValueError(f"Unsupported run format: {path}")


def load_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if not parts or parts[0].lower() in {"query-id", "qid", "query_id"}:
                continue
            qid, docid, score = str(parts[0]), str(parts[1]), int(float(parts[2]))
            qrels[qid][docid] = score
    return dict(qrels)


def load_queries(path: Path) -> Dict[str, str]:
    queries: Dict[str, str] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            qid = str(obj.get("_id") or obj.get("id") or obj.get("qid"))
            text = obj.get("text") or obj.get("query") or ""
            queries[qid] = text
    return queries


def load_positive_corpus_texts(corpus_path: Path, needed_docids: set[str]) -> Dict[str, str]:
    texts: Dict[str, str] = {}
    if not corpus_path.exists():
        print(f"[WARN] corpus not found: {corpus_path}; lexical categories will be unavailable")
        return texts
    with corpus_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            obj = json.loads(line)
            docid = str(obj.get("_id") or obj.get("id") or obj.get("docid"))
            if docid in needed_docids:
                title = obj.get("title") or ""
                text = obj.get("text") or ""
                texts[docid] = (title + " " + text).strip()
                if len(texts) == len(needed_docids):
                    break
            if i % 500000 == 0:
                print(f"[INFO] scanned {i:,} corpus lines; found {len(texts):,}/{len(needed_docids):,} positive docs")
    missing = len(needed_docids) - len(texts)
    if missing:
        print(f"[WARN] {missing} qrel-positive docs were not found in corpus")
    return texts


def tokenize(text: str) -> List[str]:
    toks = re.findall(r"[A-Za-z0-9]+", text.lower())
    return [t for t in toks if t not in STOPWORDS and len(t) > 1]


def count_entity_spans(query: str) -> int:
    # Captures title-case spans such as "Barack Obama" and acronyms/digit entities such as "U2".
    spans = re.findall(r"\b(?:[A-Z][a-z0-9]+|[A-Z]{2,}|[A-Za-z]*\d[A-Za-z0-9]*)(?:\s+(?:[A-Z][a-z0-9]+|[A-Z]{2,}|[A-Za-z]*\d[A-Za-z0-9]*))*", query)
    clean = []
    for s in spans:
        first = s.split()[0]
        if first in QUESTION_WORDS:
            # Keep multi-token entities that start after a question word only if longer than one word.
            if len(s.split()) <= 1:
                continue
        clean.append(s)
    return len(clean)


def dcg(gains: Sequence[float]) -> float:
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def ranked_docids(run_for_q: Dict[str, float]) -> List[str]:
    return [docid for docid, _ in sorted(run_for_q.items(), key=lambda x: x[1], reverse=True)]


def ndcg_at_k(run: Dict[str, Dict[str, float]], qrels: Dict[str, Dict[str, int]], qid: str, k: int) -> float:
    rel_map = qrels.get(qid, {})
    ranked = ranked_docids(run.get(qid, {}))[:k]
    gains = [rel_map.get(d, 0) for d in ranked]
    ideal = sorted([v for v in rel_map.values() if v > 0], reverse=True)[:k]
    denom = dcg(ideal)
    return dcg(gains) / denom if denom > 0 else 0.0


def recall_at_k(run: Dict[str, Dict[str, float]], qrels: Dict[str, Dict[str, int]], qid: str, k: int) -> float:
    rel_map = qrels.get(qid, {})
    positives = {d for d, v in rel_map.items() if v > 0}
    if not positives:
        return 0.0
    ranked = set(ranked_docids(run.get(qid, {}))[:k])
    return len(positives & ranked) / len(positives)


def first_positive_rank(run: Dict[str, Dict[str, float]], qrels: Dict[str, Dict[str, int]], qid: str) -> int:
    rel_map = qrels.get(qid, {})
    ranked = ranked_docids(run.get(qid, {}))
    for i, docid in enumerate(ranked, 1):
        if rel_map.get(docid, 0) > 0:
            return i
    return 999999


def percentile(values: List[float], p: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    idx = (len(xs) - 1) * p
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return xs[lo]
    return xs[lo] * (hi - idx) + xs[hi] * (idx - lo)


def bootstrap_ci(values: List[float], n_boot: int = 1000, seed: int = 13) -> Tuple[float, float]:
    if not values:
        return 0.0, 0.0
    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    return means[int(0.025 * n_boot)], means[int(0.975 * n_boot)]


def build_query_features(qids: List[str], qrels: Dict[str, Dict[str, int]], queries: Dict[str, str], pos_texts: Dict[str, str]) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float]]:
    features: Dict[str, Dict[str, Any]] = {}
    overlaps: List[float] = []
    for qid in qids:
        qtext = queries.get(qid, "")
        q_tokens = set(tokenize(qtext))
        pos_ids = [d for d, v in qrels.get(qid, {}).items() if v > 0]
        pos_tokens = set()
        for did in pos_ids:
            pos_tokens.update(tokenize(pos_texts.get(did, "")))
        overlap_recall = len(q_tokens & pos_tokens) / max(1, len(q_tokens))
        jaccard = len(q_tokens & pos_tokens) / max(1, len(q_tokens | pos_tokens))
        entity_count = count_entity_spans(qtext)
        features[qid] = {
            "query": qtext,
            "n_rel": len(pos_ids),
            "entity_count": entity_count,
            "entity_heavy": entity_count >= 2,
            "multi_hop_bridge_proxy": len(pos_ids) >= 2,
            "lexical_overlap_recall": overlap_recall,
            "lexical_jaccard": jaccard,
        }
        overlaps.append(overlap_recall)

    q25 = percentile(overlaps, 0.25)
    q75 = percentile(overlaps, 0.75)
    for qid in qids:
        ov = features[qid]["lexical_overlap_recall"]
        features[qid]["lexical_gap_high"] = ov <= q25
        features[qid]["lexical_overlap_high"] = ov >= q75
        features[qid]["bridge_gap_proxy"] = features[qid]["multi_hop_bridge_proxy"] and features[qid]["lexical_gap_high"]
    return features, {"overlap_q25": q25, "overlap_q75": q75}


def compare_pair(qids: List[str], scores: Dict[str, Dict[str, Dict[str, float]]], features: Dict[str, Dict[str, Any]], a: str, b: str, category: Optional[str] = None) -> Dict[str, Any]:
    selected = [q for q in qids if category is None or features[q].get(category, False)]
    deltas = [scores[q][a]["ndcg@10"] - scores[q][b]["ndcg@10"] for q in selected]
    wins = sum(1 for d in deltas if d > 1e-9)
    losses = sum(1 for d in deltas if d < -1e-9)
    ties = len(deltas) - wins - losses
    ci_lo, ci_hi = bootstrap_ci(deltas, n_boot=1000) if deltas else (0.0, 0.0)
    return {
        "method_a": a,
        "method_b": b,
        "category": category or "ALL",
        "n": len(selected),
        "mean_a": mean([scores[q][a]["ndcg@10"] for q in selected]) if selected else 0.0,
        "mean_b": mean([scores[q][b]["ndcg@10"] for q in selected]) if selected else 0.0,
        "mean_delta_a_minus_b": mean(deltas) if deltas else 0.0,
        "median_delta": median(deltas) if deltas else 0.0,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "wins_a": wins,
        "wins_b": losses,
        "ties": ties,
        "win_rate_a": wins / len(selected) if selected else 0.0,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]], fieldnames: Optional[List[str]] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Query-level paired analysis for L10 token retrieval.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--qrels", default=os.path.join("hotpotqa", "qrels", "test.tsv"))
    parser.add_argument("--queries", default=os.path.join("hotpotqa", "queries.jsonl"))
    parser.add_argument("--corpus", default=os.path.join("hotpotqa", "corpus.jsonl"))
    parser.add_argument("--out-dir", default="analysis")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--method", action="append", default=[], help="name=path, e.g. --method distill64=runs/e2_distill_d64.run.json")
    parser.add_argument("--compare", default="", help="Optional A:B pair for top-case output, e.g. distill64:L12_CLS")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    out_dir = root / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    qrels = load_qrels(root / args.qrels)
    queries = load_queries(root / args.queries)
    qids = sorted(qrels.keys())

    # Default run files. Missing files are skipped.
    method_paths: Dict[str, Path] = {
        "distill64": root / "runs" / "e2_distill_d64.run.json",
        "distill128": root / "runs" / "e3_distill_128.run.json",
        "distill192": root / "runs" / "e2_distill_d192.run.json",
        "L12_CLS": root / "runs" / "l12_cls_flat.run.json",
    }
    for spec in args.method:
        if "=" not in spec:
            raise ValueError("--method must be name=path")
        name, path = spec.split("=", 1)
        method_paths[name] = root / path

    runs: Dict[str, Dict[str, Dict[str, float]]] = {}
    for name, path in method_paths.items():
        if path.exists():
            runs[name] = load_run(path)
            print(f"[OK] loaded {name}: {path}")
        else:
            print(f"[SKIP] missing {name}: {path}")
    if len(runs) < 2:
        raise SystemExit("Need at least two run files for paired analysis.")

    needed_docids = {d for rels in qrels.values() for d, v in rels.items() if v > 0}
    pos_texts = load_positive_corpus_texts(root / args.corpus, needed_docids)
    features, thresholds = build_query_features(qids, qrels, queries, pos_texts)
    (out_dir / "category_thresholds.json").write_text(json.dumps(thresholds, indent=2), encoding="utf-8")

    # Per-query score table.
    scores: Dict[str, Dict[str, Dict[str, float]]] = {}
    query_rows: List[Dict[str, Any]] = []
    for qid in qids:
        row: Dict[str, Any] = {
            "qid": qid,
            "query": features[qid]["query"],
            "n_rel": features[qid]["n_rel"],
            "entity_count": features[qid]["entity_count"],
            "entity_heavy": features[qid]["entity_heavy"],
            "multi_hop_bridge_proxy": features[qid]["multi_hop_bridge_proxy"],
            "lexical_overlap_recall": features[qid]["lexical_overlap_recall"],
            "lexical_jaccard": features[qid]["lexical_jaccard"],
            "lexical_overlap_high": features[qid]["lexical_overlap_high"],
            "lexical_gap_high": features[qid]["lexical_gap_high"],
            "bridge_gap_proxy": features[qid]["bridge_gap_proxy"],
        }
        scores[qid] = {}
        for name, run in runs.items():
            s = {
                "ndcg@10": ndcg_at_k(run, qrels, qid, 10),
                "recall@10": recall_at_k(run, qrels, qid, 10),
                "recall@100": recall_at_k(run, qrels, qid, 100),
                "recall@1000": recall_at_k(run, qrels, qid, 1000),
                "first_pos_rank": float(first_positive_rank(run, qrels, qid)),
            }
            scores[qid][name] = s
            for m, v in s.items():
                row[f"{name}_{m}"] = v
        query_rows.append(row)

    write_csv(out_dir / "query_level_scores.csv", query_rows)
    print(f"[OK] wrote {out_dir / 'query_level_scores.csv'}")

    # Pairwise summaries overall and by category.
    categories = ["entity_heavy", "multi_hop_bridge_proxy", "lexical_overlap_high", "lexical_gap_high", "bridge_gap_proxy"]
    names = list(runs.keys())
    summary_rows: List[Dict[str, Any]] = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            summary_rows.append(compare_pair(qids, scores, features, a, b, None))
            for cat in categories:
                summary_rows.append(compare_pair(qids, scores, features, a, b, cat))
    write_csv(out_dir / "paired_summary.csv", summary_rows)
    print(f"[OK] wrote {out_dir / 'paired_summary.csv'}")

    # Top case analysis for selected pair.
    if args.compare:
        a, b = args.compare.split(":", 1)
    elif "distill64" in runs and "L12_CLS" in runs:
        a, b = "distill64", "L12_CLS"
    elif "distill64" in runs and "distill128" in runs:
        a, b = "distill64", "distill128"
    else:
        a, b = names[0], names[1]

    if a in runs and b in runs:
        case_rows = []
        for qid in qids:
            delta = scores[qid][a]["ndcg@10"] - scores[qid][b]["ndcg@10"]
            row = {
                "qid": qid,
                "query": features[qid]["query"],
                "method_a": a,
                "method_b": b,
                "ndcg_a": scores[qid][a]["ndcg@10"],
                "ndcg_b": scores[qid][b]["ndcg@10"],
                "delta_a_minus_b": delta,
                "first_pos_rank_a": int(scores[qid][a]["first_pos_rank"]),
                "first_pos_rank_b": int(scores[qid][b]["first_pos_rank"]),
                "entity_heavy": features[qid]["entity_heavy"],
                "lexical_overlap_recall": features[qid]["lexical_overlap_recall"],
                "lexical_gap_high": features[qid]["lexical_gap_high"],
                "lexical_overlap_high": features[qid]["lexical_overlap_high"],
                "bridge_gap_proxy": features[qid]["bridge_gap_proxy"],
            }
            case_rows.append(row)
        top_wins = sorted(case_rows, key=lambda r: -r["delta_a_minus_b"])[:50]
        top_losses = sorted(case_rows, key=lambda r: r["delta_a_minus_b"])[:50]
        out_cases = out_dir / f"top_cases_{a}_vs_{b}.csv"
        write_csv(out_cases, top_wins + top_losses)
        print(f"[OK] wrote {out_cases}")
    else:
        print(f"[WARN] selected comparison {a}:{b} not available")

    print("[DONE]")


if __name__ == "__main__":
    main()
