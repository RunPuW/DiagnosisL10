#!/usr/bin/env python3
"""
generate_l12_cls_run.py

Generate L12 CLS single-vector full-corpus retrieval baseline for HotpotQA.

This produces runs/l12_cls_flat.run.json which is required for the query-level
paired analysis (E6: L10 distilled token vs L12 CLS).

Pipeline:
  1. Encode all 5.2M documents with BGE L12 [CLS] -> 768d L2-normalized fp16
  2. Build FAISS IndexFlatIP (exact inner product search)
  3. Encode all 7,405 test queries
  4. Search top-1000 per query
  5. Evaluate nDCG@10 + Recall@{10,100,1000}
  6. Save run file + metrics

Usage:
  python generate_l12_cls_run.py --project-root . --dry-run
  python generate_l12_cls_run.py --project-root .
  python generate_l12_cls_run.py --project-root . --resume   # skip completed steps

Requires: torch, transformers, faiss-cpu, numpy.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


def log(msg: str) -> None:
    print("[{}] {}".format(time.strftime("%H:%M:%S"), msg), flush=True)


# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

def iter_corpus(path: str, max_docs: int = 0):
    n = 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = str(obj.get("_id", obj.get("id", n)))
            title = obj.get("title", "") or ""
            text = obj.get("text", "") or ""
            content = (title + " " + text).strip() if title else text.strip()
            yield pid, content
            n += 1
            if max_docs and n >= max_docs:
                return


def load_queries(path: str) -> List[dict]:
    queries = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    return queries


def load_qrels(path: str) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            if parts[0].lower() in ("query-id", "qid", "query_id"):
                continue
            qid, cid, score = str(parts[0]), str(parts[1]), int(float(parts[2]))
            qrels.setdefault(qid, {})[cid] = score
    return qrels


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def load_l12_model(model_path: str, device: str):
    """Load full BGE model (L12, no truncation)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    model = AutoModel.from_pretrained(model_path)
    model.eval().half().to(device)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    log("[OK] loaded {} (full {} layers)".format(model_path, len(model.encoder.layer)))
    return model, tokenizer


def encode_cls_batch(model, tokenizer, texts: List[str], maxlen: int, device: str):
    """Encode texts -> CLS embeddings (B, 768) fp16 on CPU."""
    import torch
    enc = tokenizer(texts, truncation=True, max_length=maxlen,
                    padding=True, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
    cls = out.last_hidden_state[:, 0, :]          # (B, 768)
    cls = torch.nn.functional.normalize(cls.float(), dim=-1).half()
    return cls.cpu().numpy()


# ---------------------------------------------------------------------------
# Step 1: Encode documents
# ---------------------------------------------------------------------------

def encode_documents(args, model, tokenizer) -> Tuple[Optional[np.ndarray], List[str]]:
    """Encode all documents. Returns (embeddings, pids) or (None, pids) if checkpoint exists."""
    ckpt_path = Path(args.out_dir) / "cls_embeddings.f16.mmap"
    pids_path = Path(args.out_dir) / "pids.npy"
    n_docs_path = Path(args.out_dir) / "n_docs.txt"

    # count docs first
    n_docs = 0
    for _ in iter_corpus(args.corpus, 0):
        n_docs += 1
    log("corpus has {} docs".format(n_docs))

    # check if checkpoint exists
    if args.resume and ckpt_path.exists() and pids_path.exists():
        saved_n = int(n_docs_path.read_text().strip()) if n_docs_path.exists() else 0
        if saved_n == n_docs:
            log("[SKIP] document encoding checkpoint exists ({} docs)".format(n_docs))
            emb = np.memmap(str(ckpt_path), dtype=np.float16, mode="r",
                            shape=(n_docs, 768))
            pids = list(np.load(str(pids_path), allow_pickle=True))
            return emb, pids
        else:
            log("[WARN] checkpoint has {} docs but corpus has {}; re-encoding".format(saved_n, n_docs))

    # encode from scratch
    emb = np.memmap(str(ckpt_path), dtype=np.float16, mode="w+",
                    shape=(n_docs, 768))
    pids = []
    batch_texts = []
    batch_pids = []
    cursor = 0
    t0 = time.time()

    for pid, content in iter_corpus(args.corpus, 0):
        pids.append(pid)
        batch_texts.append(content)
        batch_pids.append(pid)

        if len(batch_texts) >= args.enc_batch:
            cls_emb = encode_cls_batch(model, tokenizer, batch_texts,
                                       args.doc_maxlen, args.device)
            emb[cursor:cursor + cls_emb.shape[0]] = cls_emb
            cursor += cls_emb.shape[0]
            batch_texts = []
            batch_pids = []
            if cursor % (args.enc_batch * 100) == 0:
                elapsed = time.time() - t0
                rate = cursor / max(elapsed, 1e-6)
                eta = (n_docs - cursor) / max(rate, 1e-6)
                log("encoded {}/{} docs ({:.0f} docs/s, ETA {:.0f}s)".format(
                    cursor, n_docs, rate, eta))

    # flush remaining
    if batch_texts:
        cls_emb = encode_cls_batch(model, tokenizer, batch_texts,
                                   args.doc_maxlen, args.device)
        emb[cursor:cursor + cls_emb.shape[0]] = cls_emb
        cursor += cls_emb.shape[0]

    emb.flush()
    assert cursor == n_docs, "encoded {} != expected {}".format(cursor, n_docs)
    np.save(str(pids_path), np.array(pids, dtype=object))
    n_docs_path.write_text(str(n_docs))
    log("[OK] encoded {} docs in {:.1f}s".format(n_docs, time.time() - t0))
    return emb, pids


# ---------------------------------------------------------------------------
# Step 2: Build FAISS flat index
# ---------------------------------------------------------------------------

def build_flat_index(emb: np.ndarray, n_docs: int, dim: int, out_path: str,
                     resume: bool = False, use_gpu: bool = False) -> object:
    """Build or load FAISS IndexFlatIP."""
    import faiss

    if resume and os.path.exists(out_path):
        log("[SKIP] FAISS index already exists at {}".format(out_path))
        return faiss.read_index(out_path)

    log("building FAISS IndexFlatIP for {} x {} ...".format(n_docs, dim))
    t0 = time.time()

    # load all embeddings into float32
    X = np.array(emb, dtype=np.float32)           # (n_docs, 768)
    assert X.shape[0] == n_docs

    index = faiss.IndexFlatIP(dim)
    if use_gpu:
        try:
            res = faiss.StandardGpuResources()
            index = faiss.index_cpu_to_gpu(res, 0, index)
            log("[OK] using GPU FAISS")
        except Exception as e:
            log("[WARN] GPU FAISS failed ({}), using CPU".format(e))

    # add in chunks to show progress
    chunk = 500000
    for s in range(0, n_docs, chunk):
        e = min(s + chunk, n_docs)
        index.add(X[s:e])
        log("  added {}/{} vectors".format(e, n_docs))

    # save as CPU index
    if use_gpu:
        index = faiss.index_gpu_to_cpu(index)
    faiss.write_index(index, out_path)
    log("[OK] built FAISS flat index in {:.1f}s, saved to {}".format(
        time.time() - t0, out_path))
    return index


# ---------------------------------------------------------------------------
# Step 3: Retrieve
# ---------------------------------------------------------------------------

def retrieve(args, model, tokenizer, index, pids: List[str],
             qrels_path: str) -> Tuple[Dict, Dict]:
    """Encode queries, search, evaluate. Returns (run_dict, metrics)."""
    import faiss

    queries = load_queries(args.queries)
    if qrels_path:
        eval_qids = set(load_qrels(qrels_path).keys())
        queries = [q for q in queries if str(q["_id"]) in eval_qids]
        log("[OK] filtered to {} queries judged in qrels".format(len(queries)))
    if args.max_queries:
        queries = queries[:args.max_queries]

    # encode queries
    log("encoding {} queries ...".format(len(queries)))
    t0 = time.time()
    texts = [args.query_instruction + (q.get("text", "") or "") for q in queries]
    all_q_emb = []
    for s in range(0, len(texts), args.enc_batch):
        chunk = texts[s:s + args.enc_batch]
        cls_emb = encode_cls_batch(model, tokenizer, chunk,
                                   args.query_maxlen, args.device)
        all_q_emb.append(cls_emb)
    Q = np.concatenate(all_q_emb, axis=0).astype(np.float32)
    log("[OK] encoded {} queries in {:.1f}s".format(len(queries), time.time() - t0))

    # search
    log("searching top-{} for {} queries ...".format(args.depth, len(queries)))
    t0 = time.time()
    D, I = index.search(Q, args.depth)
    log("[OK] search done in {:.1f}s".format(time.time() - t0))

    # build run dict
    run = {}
    for i, q in enumerate(queries):
        qid = str(q["_id"])
        ranked = []
        for j in range(args.depth):
            idx = I[i][j]
            if idx < 0:
                continue
            ranked.append((str(pids[idx]), float(D[i][j])))
        run[qid] = dict(ranked)

    # evaluate
    metrics = {}
    if qrels_path:
        metrics = evaluate(run, qrels_path)
    return run, metrics


def evaluate(run: Dict, qrels_path: str) -> Dict:
    """Compute nDCG@10 + Recall@{10,100,1000}."""
    qrels = load_qrels(qrels_path)
    ndcg10 = []
    recall = {10: [], 100: [], 1000: []}

    def dcg(gains):
        return sum(g / math.log2(i + 2) for i, g in enumerate(gains))

    for qid, rel_map in qrels.items():
        ranked = sorted(run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
        ranked_ids = [d for d, _ in ranked]
        n_rel = sum(1 for v in rel_map.values() if v > 0)
        # nDCG@10
        gains = [rel_map.get(d, 0) for d in ranked_ids[:10]]
        idcg = dcg(sorted(rel_map.values(), reverse=True)[:10])
        ndcg10.append(dcg(gains) / idcg if idcg > 0 else 0.0)
        # Recall@k
        for k in recall:
            hit = sum(1 for d in ranked_ids[:k] if rel_map.get(d, 0) > 0)
            recall[k].append(hit / n_rel if n_rel > 0 else 0.0)

    m = lambda xs: float(np.mean(xs)) if xs else 0.0
    metrics = {"ndcg@10": round(m(ndcg10), 4)}
    for k in recall:
        metrics["recall@{}".format(k)] = round(m(recall[k]), 4)

    log("nDCG@10     = {:.4f}  (over {} queries)".format(m(ndcg10), len(ndcg10)))
    for k in sorted(recall):
        log("Recall@{:<4} = {:.4f}".format(k, m(recall[k])))
    return metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Generate L12 CLS single-vector full-corpus retrieval baseline.")
    parser.add_argument("--project-root", default=".")
    parser.add_argument("--corpus", default=os.path.join("hotpotqa", "corpus.jsonl"))
    parser.add_argument("--queries", default=os.path.join("hotpotqa", "queries.jsonl"))
    parser.add_argument("--qrels", default=os.path.join("hotpotqa", "qrels", "test.tsv"))
    parser.add_argument("--model", default="bge-base-en-v1.5")
    parser.add_argument("--out-dir", default="index_l12_cls")
    parser.add_argument("--run-out", default=os.path.join("runs", "l12_cls_flat.run.json"))
    parser.add_argument("--results-out", default=os.path.join("results", "results.jsonl"))
    parser.add_argument("--doc-maxlen", type=int, default=180)
    parser.add_argument("--query-maxlen", type=int, default=32)
    parser.add_argument("--query-instruction", default="",
                        help="BGE retrieval instruction prefix")
    parser.add_argument("--enc-batch", type=int, default=384,
                        help="batch size for GPU encoding")
    parser.add_argument("--depth", type=int, default=1000,
                        help="results per query")
    parser.add_argument("--max-queries", type=int, default=0,
                        help="0 = all test queries")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--gpu-index", action="store_true",
                        help="use GPU for FAISS search (requires faiss-gpu)")
    parser.add_argument("--resume", action="store_true",
                        help="skip completed steps")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    root = Path(args.project_root).resolve()
    args.corpus = str(root / args.corpus)
    args.queries = str(root / args.queries)
    args.qrels = str(root / args.qrels)
    args.out_dir = str(root / args.out_dir)
    args.run_out = str(root / args.run_out)
    args.results_out = str(root / args.results_out)

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.run_out), exist_ok=True)
    os.makedirs(os.path.dirname(args.results_out), exist_ok=True)

    # resolve model path
    model_path = args.model
    if not os.path.isabs(model_path) and os.path.isdir(str(root / model_path)):
        model_path = str(root / model_path)
    args.model = model_path

    if args.dry_run:
        n_docs = sum(1 for _ in iter_corpus(args.corpus, 0))
        gib = n_docs * 768 * 2 / (1024 ** 3)
        print("[DRY-RUN] corpus docs  : {}".format(n_docs))
        print("[DRY-RUN] CLS fp16     : {:.1f} GiB".format(gib))
        print("[DRY-RUN] FAISS flat   : {:.1f} GiB (fp32)".format(gib * 2))
        print("[DRY-RUN] total est    : {:.1f} GiB".format(gib * 3))
        return

    print("=" * 70)
    print("L12 CLS FULL-CORPUS BASELINE GENERATION")
    print("Project root : {}".format(root))
    print("Model        : {}".format(args.model))
    print("Output       : {}".format(args.run_out))
    print("=" * 70)

    # load model
    model, tokenizer = load_l12_model(args.model, args.device)

    # Step 1: encode documents
    t_total = time.time()
    emb, pids = encode_documents(args, model, tokenizer)
    n_docs = len(pids)

    # Step 2: build FAISS index
    faiss_path = os.path.join(args.out_dir, "flat.index")
    index = build_flat_index(emb, n_docs, 768, faiss_path,
                             resume=args.resume, use_gpu=args.gpu_index)

    # free document embeddings from memory
    del emb

    # Step 3: retrieve + evaluate
    run, metrics = retrieve(args, model, tokenizer, index, pids, args.qrels)

    # save run
    with open(args.run_out, "w", encoding="utf-8") as f:
        json.dump(run, f)
    log("[OK] saved run to {}".format(args.run_out))

    # append to results.jsonl
    config = {
        "proj_dim": 768,
        "layer": 12,
        "index_dir": args.out_dir,
        "method": "L12_CLS_flat",
    }
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tag": "L12_CLS_flat",
        "config": config,
        "metrics": metrics,
        "seconds": round(time.time() - t_total, 1),
        "n_queries": len(run),
    }
    with open(args.results_out, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    log("[OK] appended result to {}".format(args.results_out))
    log("[DONE] total time: {:.1f}s".format(time.time() - t_total))


if __name__ == "__main__":
    main()
