#!/usr/bin/env python3
"""
Full-corpus L10 token-level retrieval over a ColBERT-style index built by encode_l10.py.

Pipeline per query (ColBERT end-to-end style):
  1. encode query with BGE -> L10 -> PCA proj (proj_dim) -> L2-normalize  => Q (nq, proj_dim)
  2. candidate generation: for each query token, FAISS top-k nearest doc tokens
     -> map token ids back to pids (tok2pid) -> union of candidate pids
  3. refinement: load each candidate doc's full token embeddings, exact MaxSim:
       score(q,d) = sum_i max_j  q_i . d_j
     rank, keep top-1000.

Index choice note:
  A flat fp16 index over ~523M x 128 vectors is ~134 GiB and will NOT fit an 80GB A100.
  IVFPQ (m=64, 8 bit) is ~33 GiB and fits, with approximate candidate generation only;
  the exact MaxSim refinement still uses the stored fp16 vectors, so final scores are exact.
  For best speed move the index to GPU: faiss.index_cpu_to_all_gpus(index).

Usage:
  python retrieve_l10.py --index-dir ./hotpot_index \
      --queries queries.jsonl --qrels qrels/test.tsv --run-out run.json

Requires: faiss-cpu, torch, transformers, sklearn (via encode_l10). Eval is built-in (numpy only).
On Windows, faiss runs on CPU (faiss-gpu has no reliable Windows build); the A100 is still used
for the model forward via CUDA torch, so only candidate search/index build stays on CPU.
ASCII-only by design.
"""

import argparse
import json
import os
import time

import numpy as np

from encode_l10 import log, load_model, encode_tokens


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--index-dir", required=True)
    p.add_argument("--queries", required=True, help="BEIR queries.jsonl with _id/text")
    p.add_argument("--qrels", default="", help="BEIR qrels tsv (query-id corpus-id score); enables eval")
    p.add_argument("--run-out", default="run.json")
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--query-maxlen", type=int, default=32)
    p.add_argument("--query-instruction", default="",
                   help='BGE retrieval instruction, e.g. "Represent this sentence for searching relevant passages: "')
    p.add_argument("--device", default="cuda")
    # FAISS IVFPQ
    p.add_argument("--faiss-path", default="", help="save/load trained index here (default: index-dir/ivfpq.faiss)")
    p.add_argument("--nlist", type=int, default=16384,
                   help="IVF lists; ~16k suits hundreds of M vectors and trains/adds far faster than 65k")
    p.add_argument("--pq-m", type=int, default=64, help="proj_dim must be divisible by pq_m")
    p.add_argument("--nprobe", type=int, default=64)
    p.add_argument("--train-size", type=int, default=2000000)
    p.add_argument("--add-chunk", type=int, default=2000000)
    p.add_argument("--gpu-index", action="store_true", help="move FAISS index to GPU for search")
    # retrieval params
    p.add_argument("--tok-topk", type=int, default=128, help="doc tokens retrieved per query token")
    p.add_argument("--max-cand", type=int, default=1024, help="cap candidate docs per query (by token-hit count)")
    p.add_argument("--depth", type=int, default=1000, help="results returned per query")
    p.add_argument("--query-batch", type=int, default=64, help="queries encoded+searched together (speed)")
    p.add_argument("--max-queries", type=int, default=0)
    # bookkeeping
    p.add_argument("--tag", default="", help="label for this run, written to the results file")
    p.add_argument("--results", default="", help="append metrics as one JSON line to this file")
    return p.parse_args()


def load_index_assets(d):
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    dim = int(meta["proj_dim"])
    total = int(meta["total_tokens"])
    emb = np.memmap(os.path.join(d, "embeddings.f16.mmap"), dtype=np.float16, mode="r").reshape(total, dim)
    doclens = np.load(os.path.join(d, "doclens.npy"))
    offsets = np.load(os.path.join(d, "offsets.npy"))
    pids = np.load(os.path.join(d, "pids.npy"), allow_pickle=True)
    pz = np.load(os.path.join(d, "proj.npz"))
    mean, comp = pz["mean"], pz["components"]
    tok2pid = np.repeat(np.arange(len(doclens), dtype=np.int32), doclens)  # (total_tokens,)
    log("[OK] loaded index: docs={} tokens={} dim={}".format(len(doclens), total, dim))
    return emb, doclens, offsets, pids, mean, comp, dim, meta, tok2pid


def build_or_load_faiss(emb, dim, args):
    import faiss
    ncpu = os.cpu_count() or 1
    faiss.omp_set_num_threads(ncpu)
    log("faiss using {} CPU threads".format(ncpu))
    path = args.faiss_path or os.path.join(args.index_dir, "ivfpq.faiss")
    if os.path.exists(path):
        log("loading FAISS index from {}".format(path))
        index = faiss.read_index(path)
    else:
        assert dim % args.pq_m == 0, "proj_dim ({}) must be divisible by pq_m ({})".format(dim, args.pq_m)
        quantizer = faiss.IndexFlatIP(dim)
        index = faiss.IndexIVFPQ(quantizer, dim, args.nlist, args.pq_m, 8, faiss.METRIC_INNER_PRODUCT)
        ntrain = min(args.train_size, emb.shape[0])
        rng = np.random.default_rng(0)
        tr_idx = np.sort(rng.choice(emb.shape[0], ntrain, replace=False))
        tr = np.ascontiguousarray(emb[tr_idx].astype(np.float32))
        log("training IVFPQ nlist={} m={} on {} vecs ...".format(args.nlist, args.pq_m, ntrain))
        t0 = time.time()
        index.train(tr)
        log("[OK] trained in {:.1f}s; adding {} vectors ...".format(time.time() - t0, emb.shape[0]))
        for s in range(0, emb.shape[0], args.add_chunk):
            e = min(s + args.add_chunk, emb.shape[0])
            index.add(np.ascontiguousarray(emb[s:e].astype(np.float32)))
            log("added {}/{}".format(e, emb.shape[0]))
        faiss.write_index(index, path)
        log("[OK] wrote FAISS index to {}".format(path))
    index.nprobe = args.nprobe
    if args.gpu_index:
        index = faiss.index_cpu_to_all_gpus(index)
        log("[OK] moved FAISS index to GPU")
    return index


def maxsim_refine(emb, offsets, cand_pids, Q):
    """Exact MaxSim over candidate docs, vectorized, with disk-friendly reads.

    Q is (nq, dim) fp32 torch tensor on device. Returns scores aligned to the input
    cand_pids order. With only 32 GiB RAM the 83 GiB mmap cannot be resident, so the
    dominant cost is random disk reads; we sort candidates by on-disk offset so the
    memmap is traversed front-to-back (near-sequential) instead of seeking around.
    """
    import torch
    device = Q.device
    # read in ascending disk order
    sort = np.argsort(offsets[cand_pids])                    # positions into cand_pids
    sorted_pids = cand_pids[sort]
    starts = offsets[sorted_pids]
    ends = offsets[sorted_pids + 1]
    lens = (ends - starts).astype(np.int64)
    M = np.concatenate([np.asarray(emb[starts[i]:ends[i]]) for i in range(len(sorted_pids))],
                       axis=0).astype(np.float32)            # (sumL, dim), disk order
    Mt = torch.from_numpy(M).to(device, non_blocking=True)
    sims = Q @ Mt.t()                                        # (nq, sumL)
    seg = torch.repeat_interleave(
        torch.arange(len(sorted_pids), device=device),
        torch.as_tensor(lens, device=device))               # (sumL,)
    nq = sims.shape[0]
    ndoc = len(sorted_pids)
    out = torch.full((nq, ndoc), -1e9, device=device)
    out.scatter_reduce_(1, seg.unsqueeze(0).expand(nq, -1), sims, reduce="amax", include_self=True)
    scores_sorted = out.sum(dim=0).cpu().numpy()             # aligned to sorted_pids
    # undo the disk-order sort so scores align to the input cand_pids order
    scores = np.empty_like(scores_sorted)
    scores[sort] = scores_sorted
    return scores


def main():
    import torch
    args = parse_args()
    emb, doclens, offsets, pids, mean, comp, dim, meta, tok2pid = load_index_assets(args.index_dir)
    index = build_or_load_faiss(emb, dim, args)

    model = load_model(args.model, int(meta["layer"]), args.device)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)
    mean_t = torch.from_numpy(mean).to(args.device).half()
    comp_t = torch.from_numpy(comp).to(args.device).half().t().contiguous()

    queries = []
    with open(args.queries, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                queries.append(json.loads(line))
    log("loaded {} queries from file".format(len(queries)))
    if args.qrels:
        # BEIR queries.jsonl holds all splits (train+dev+test); keep only the
        # queries judged in THIS qrels file, otherwise we retrieve ~13x too many.
        eval_qids = set(load_qrels(args.qrels).keys())
        queries = [q for q in queries if str(q["_id"]) in eval_qids]
        log("[OK] filtered to {} queries judged in qrels".format(len(queries)))
    if args.max_queries:
        queries = queries[:args.max_queries]
    log("retrieving for {} queries".format(len(queries)))

    run = {}
    t0 = time.time()
    B = args.query_batch
    for start in range(0, len(queries), B):
        chunk = queries[start:start + B]
        texts = [(args.query_instruction + (q.get("text", "") or "")).strip() for q in chunk]

        # encode the whole query batch in one forward pass, then project per query
        hidden, mask = encode_tokens(model, tok, texts, args.query_maxlen, args.device)
        Qlist = []
        for i in range(len(texts)):
            Qi = hidden[i][mask[i]]                              # (nq_i, 768)
            Qi = (Qi - mean_t) @ comp_t                          # (nq_i, dim)
            Qi = torch.nn.functional.normalize(Qi.float(), dim=-1)
            Qlist.append(Qi)
        lens = [int(q.shape[0]) for q in Qlist]

        # ONE faiss search for every query token in the batch (amortizes call overhead)
        bigQ = torch.cat(Qlist, dim=0)                           # (sum_nq, dim)
        Qnp = np.ascontiguousarray(bigQ.cpu().numpy().astype(np.float32))
        _, I = index.search(Qnp, args.tok_topk)                  # (sum_nq, topk)

        pos = 0
        for j, q in enumerate(chunk):
            qid = str(q["_id"])
            nq = lens[j]
            Ij = I[pos:pos + nq]                                 # this query's token hits
            pos += nq
            cand_tok = Ij.reshape(-1)
            cand_tok = cand_tok[cand_tok >= 0]
            if cand_tok.size == 0:
                run[qid] = {}
                continue
            hit_pids = tok2pid[cand_tok]
            uniq, cnt = np.unique(hit_pids, return_counts=True)
            if uniq.shape[0] > args.max_cand:
                keep = np.argsort(-cnt)[:args.max_cand]
                cand_pids = uniq[keep]
            else:
                cand_pids = uniq
            scores = maxsim_refine(emb, offsets, cand_pids, Qlist[j])
            topk = min(args.depth, len(cand_pids))
            order = np.argsort(-scores)[:topk]
            run[qid] = {str(pids[cand_pids[o]]): float(scores[o]) for o in order}

        done = min(start + B, len(queries))
        if done % (B * 5) == 0 or done == len(queries):
            log("retrieved {}/{} queries ({:.2f} q/s)".format(
                done, len(queries), done / max(time.time() - t0, 1e-6)))

    with open(args.run_out, "w", encoding="utf-8") as f:
        json.dump(run, f)
    log("[OK] wrote run to {} ({:.1f}s total)".format(args.run_out, time.time() - t0))

    if args.qrels:
        metrics = evaluate(run, args.qrels)
        if args.results:
            config = {
                "proj_dim": int(meta["proj_dim"]),
                "layer": int(meta["layer"]),
                "index_dir": args.index_dir,
                "nprobe": int(args.nprobe),
                "tok_topk": int(args.tok_topk),
                "max_cand": int(args.max_cand),
            }
            log_result(args.results, args.tag or args.index_dir, config, metrics,
                       seconds=round(time.time() - t0, 1), n_queries=len(queries))


def log_result(path, tag, config, metrics, seconds=None, n_queries=None):
    rec = {
        "time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "tag": tag,
        "config": config,
        "metrics": metrics,
        "seconds": seconds,
        "n_queries": n_queries,
    }
    d = os.path.dirname(path)
    if d:
        os.makedirs(d, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    log("[OK] appended result (tag={}) to {}".format(tag, path))


def load_qrels(path):
    """Read a BEIR qrels tsv (query-id  corpus-id  score); tolerate header + spaces."""
    qrels = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 3:
                parts = line.split()
            qid, cid, score = parts[0], parts[1], parts[2]
            if qid.lower() == "query-id":
                continue
            qrels.setdefault(qid, {})[cid] = int(score)
    return qrels


def _dcg(gains):
    import math
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate(run, qrels_path, ks=(10, 100, 1000)):
    """Self-contained nDCG@10 + Recall@k (linear gain, log2 discount; matches trec_eval)."""
    qrels = load_qrels(qrels_path)
    ndcg10 = []
    recall = {k: [] for k in ks}
    for qid, rel_map in qrels.items():
        ranked = sorted(run.get(qid, {}).items(), key=lambda x: x[1], reverse=True)
        ranked_ids = [d for d, _ in ranked]
        n_rel = sum(1 for v in rel_map.values() if v > 0)
        # nDCG@10
        gains = [rel_map.get(d, 0) for d in ranked_ids[:10]]
        idcg = _dcg(sorted(rel_map.values(), reverse=True)[:10])
        ndcg10.append(_dcg(gains) / idcg if idcg > 0 else 0.0)
        # Recall@k
        for k in ks:
            hit = sum(1 for d in ranked_ids[:k] if rel_map.get(d, 0) > 0)
            recall[k].append(hit / n_rel if n_rel > 0 else 0.0)
    mean = lambda xs: float(np.mean(xs)) if xs else 0.0
    metrics = {"ndcg@10": round(mean(ndcg10), 4)}
    for k in ks:
        metrics["recall@{}".format(k)] = round(mean(recall[k]), 4)
    log("nDCG@10     = {:.4f}  (over {} queries)".format(mean(ndcg10), len(ndcg10)))
    for k in ks:
        log("Recall@{:<4} = {:.4f}".format(k, mean(recall[k])))
    return metrics


if __name__ == "__main__":
    main()
