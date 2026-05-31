#!/usr/bin/env python3
"""
analysis_and_figures.py - Query-level paired analysis for L10 retrieval.

Compares distill_64 / distill_128 / distill_192 at query level to understand
where dimension helps and where it doesn't.

Usage:
  python analysis_and_figures.py

Requires: numpy, json. Reads from runs/ and results/.
ASCII-only by design.

Note: Figure generation is in plot_main_figures.py (separated for clarity).
"""

import json
import math
import os
import numpy as np

# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_run(path):
    """Load a .run.json file: {qid: {docid: score, ...}, ...}"""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_qrels(path):
    """Read BEIR qrels tsv -> {qid: {docid: score, ...}}"""
    qrels = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if parts[0].lower() == "query-id":
                continue
            qid, cid, score = parts[0], parts[1], int(parts[2])
            qrels.setdefault(qid, {})[cid] = score
    return qrels


def load_queries(path):
    """Load queries.jsonl -> {qid: text}"""
    queries = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            queries[str(obj["_id"])] = obj.get("text", "") or ""
    return queries


def per_query_ndcg(run, qrels, k=10):
    """Compute per-query nDCG@k. Returns {qid: ndcg}"""
    def dcg(gains):
        return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

    results = {}
    for qid, rel_map in qrels.items():
        ranked = sorted(run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
        ranked_ids = [d for d, _ in ranked[:k]]
        gains = [rel_map.get(d, 0) for d in ranked_ids]
        idcg = dcg(sorted(rel_map.values(), reverse=True)[:k])
        results[qid] = dcg(gains) / idcg if idcg > 0 else 0.0
    return results


def per_query_recall(run, qrels, k=1000):
    """Compute per-query Recall@k. Returns {qid: recall}"""
    results = {}
    for qid, rel_map in qrels.items():
        n_rel = sum(1 for v in rel_map.values() if v > 0)
        if n_rel == 0:
            results[qid] = 0.0
            continue
        ranked = sorted(run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
        ranked_ids = [d for d, _ in ranked[:k]]
        hit = sum(1 for d in ranked_ids if rel_map.get(d, 0) > 0)
        results[qid] = hit / n_rel
    return results


# ---------------------------------------------------------------------------
# Query classification
# ---------------------------------------------------------------------------

def classify_query(qid, qrels, query_text):
    """Classify a query into categories based on simple heuristics.

    Categories:
      - entity_heavy: query contains capitalized proper nouns (2+)
      - multi_hop_bridge: query has 2+ relevant passages (typical HotpotQA)

    Note: lexical_overlap_high / lexical_gap_high require corpus text
    (not loaded here), so they are omitted.
    """
    n_rel = sum(1 for v in qrels.get(qid, {}).values() if v > 0)
    is_multi_hop = (n_rel >= 2)

    words = query_text.split()
    entities = [w for w in words if len(w) > 1 and w[0].isupper() and not w.isupper()]
    is_entity_heavy = len(entities) >= 2

    return {
        "multi_hop_bridge": is_multi_hop,
        "entity_heavy": is_entity_heavy,
    }


# ---------------------------------------------------------------------------
# Paired analysis
# ---------------------------------------------------------------------------

def paired_analysis(qids, ndcg_a, ndcg_b, name_a, name_b, categories):
    """Compare two methods at query level."""
    wins = []
    losses = []
    ties = 0
    for qid in qids:
        a = ndcg_a.get(qid, 0)
        b = ndcg_b.get(qid, 0)
        diff = a - b
        if abs(diff) < 1e-6:
            ties += 1
        elif diff > 0:
            wins.append((qid, diff))
        else:
            losses.append((qid, -diff))

    wins.sort(key=lambda x: -x[1])
    losses.sort(key=lambda x: -x[1])

    print("\n  {} vs {}:".format(name_a, name_b))
    print("    {} wins, {} losses, {} ties".format(len(wins), len(losses), ties))
    print("    avg delta: {:.4f}".format(
        np.mean([ndcg_a.get(q, 0) - ndcg_b.get(q, 0) for q in qids])))

    # category breakdown
    for cat_name, cat_fn in categories.items():
        cat_qids = [q for q in qids if cat_fn(q)]
        if not cat_qids:
            continue
        cat_diffs = [ndcg_a.get(q, 0) - ndcg_b.get(q, 0) for q in cat_qids]
        cat_wins = sum(1 for d in cat_diffs if d > 1e-6)
        cat_losses = sum(1 for d in cat_diffs if d < -1e-6)
        print("    [{}] n={}, avg_diff={:.4f}, {} wins / {} losses".format(
            cat_name, len(cat_qids), np.mean(cat_diffs), cat_wins, cat_losses))


def run_paired_analysis():
    """Main paired analysis: distill_64 vs distill_128 vs distill_192."""
    print("=" * 70)
    print("QUERY-LEVEL PAIRED ANALYSIS")
    print("=" * 70)

    ROOT = os.path.dirname(os.path.abspath(__file__))
    qrels = load_qrels(os.path.join(ROOT, "hotpotqa", "qrels", "test.tsv"))
    queries = load_queries(os.path.join(ROOT, "hotpotqa", "queries.jsonl"))
    qids = sorted(qrels.keys())

    # load available run files
    run_files = {
        "distill_64": os.path.join(ROOT, "runs", "e2_distill_d64.run.json"),
        "distill_128": os.path.join(ROOT, "runs", "e3_distill_128.run.json"),
        "distill_192": os.path.join(ROOT, "runs", "e2_distill_d192.run.json"),
    }
    # optional: L12 CLS flat (regenerated)
    l12_path = os.path.join(ROOT, "runs", "l12_cls_flat.run.json")
    if os.path.exists(l12_path):
        run_files["L12_CLS"] = l12_path

    runs = {}
    ndcgs = {}
    for name, path in run_files.items():
        if os.path.exists(path):
            runs[name] = load_run(path)
            ndcgs[name] = per_query_ndcg(runs[name], qrels, k=10)
            mean = np.mean(list(ndcgs[name].values()))
            print("[OK] loaded {} -> mean nDCG@10 = {:.4f}".format(name, mean))
        else:
            print("[SKIP] {} not found at {}".format(name, path))

    # classify queries
    categories = {
        "multi_hop_bridge": lambda qid: classify_query(
            qid, qrels, queries.get(qid, ""))["multi_hop_bridge"],
        "entity_heavy": lambda qid: classify_query(
            qid, qrels, queries.get(qid, ""))["entity_heavy"],
    }

    # pairwise comparisons
    names = list(ndcgs.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            paired_analysis(qids, ndcgs[names[i]], ndcgs[names[j]],
                            names[i], names[j], categories)

    # extreme queries analysis
    if "distill_64" in ndcgs and "distill_128" in ndcgs:
        print("\n" + "-" * 70)
        print("TOP 10 QUERIES WHERE distill_64 BEATS distill_128:")
        print("-" * 70)
        diffs = [(q, ndcgs["distill_64"].get(q, 0) - ndcgs["distill_128"].get(q, 0))
                 for q in qids]
        diffs.sort(key=lambda x: -x[1])
        for qid, diff in diffs[:10]:
            qt = queries.get(qid, "")[:80]
            n64 = ndcgs["distill_64"].get(qid, 0)
            n128 = ndcgs["distill_128"].get(qid, 0)
            print("  {} | d64={:.4f} d128={:.4f} diff={:+.4f} | {}".format(
                qid, n64, n128, diff, qt))

        print("\nTOP 10 QUERIES WHERE distill_128 BEATS distill_64:")
        print("-" * 70)
        diffs.sort(key=lambda x: x[1])
        for qid, diff in diffs[:10]:
            qt = queries.get(qid, "")[:80]
            n64 = ndcgs["distill_64"].get(qid, 0)
            n128 = ndcgs["distill_128"].get(qid, 0)
            print("  {} | d64={:.4f} d128={:.4f} diff={:+.4f} | {}".format(
                qid, n64, n128, diff, qt))

    return ndcgs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    run_paired_analysis()
