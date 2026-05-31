#!/usr/bin/env python3
"""
Encode a BEIR-format corpus with BGE-base-en-v1.5 up to layer L10,
project token embeddings 768 -> proj_dim (PCA by default), L2-normalize,
and store in ColBERT-style layout.

Storage layout (under --out-dir):
  embeddings.f16.mmap : float16 memmap, shape (total_tokens, proj_dim), doc-major order
  doclens.npy         : int32,  shape (n_docs,)      kept tokens per doc
  offsets.npy         : int64,  shape (n_docs + 1,)  prefix sum of doclens
  pids.npy            : object, shape (n_docs,)      original passage ids
  proj.npz            : pca "mean" (768,) + "components" (proj_dim, 768)
  meta.json           : config + totals

Usage:
  # disk/time estimate only (Pass 1 tokenization, no GPU forward)
  python encode_l10.py --corpus corpus.jsonl --out-dir ./hotpot_index --dry-run

  # full encode
  python encode_l10.py --corpus corpus.jsonl --out-dir ./hotpot_index

  # validate the pipeline on a 100k subset first
  python encode_l10.py --corpus corpus.jsonl --out-dir ./hotpot_index_small --max-docs 100000

NOTE: ASCII-only output and comments by design.
"""

import argparse
import json
import os
import time

import numpy as np


def log(msg):
    print("[{}] {}".format(time.strftime("%H:%M:%S"), msg), flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True, help="BEIR corpus.jsonl with _id/title/text")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--layer", type=int, default=10, help="keep first N transformer layers; last_hidden_state == L{N}")
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--doc-maxlen", type=int, default=180)
    p.add_argument("--tok-batch", type=int, default=2000, help="batch size for the tokenize-only Pass 1")
    p.add_argument("--enc-batch", type=int, default=256, help="batch size for the GPU encode Pass 2")
    p.add_argument("--pca-docs", type=int, default=20000, help="max docs sampled to fit PCA")
    p.add_argument("--pca-tokens", type=int, default=1000000, help="max token vectors used to fit PCA")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-docs", type=int, default=0, help="0 = all; otherwise cap for a smoke test")
    p.add_argument("--proj-from", default="",
                   help="load mean+components from this npz (e.g. a distilled head) instead of fitting PCA")
    p.add_argument("--dry-run", action="store_true", help="stop after Pass 1 storage estimate")
    return p.parse_args()


def iter_corpus(path, max_docs=0):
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


# ---------------------------------------------------------------------------
# Pass 1: tokenize only, count tokens per doc (cheap, CPU, no model forward)
# ---------------------------------------------------------------------------
def pass1(args, tokenizer):
    t0 = time.time()
    pids = []
    doclens = []
    total = 0
    batch = []

    def flush(texts):
        enc = tokenizer(texts, truncation=True, max_length=args.doc_maxlen, add_special_tokens=True)
        return [len(x) for x in enc["input_ids"]]

    for pid, content in iter_corpus(args.corpus, args.max_docs):
        pids.append(pid)
        batch.append(content)
        if len(batch) >= args.tok_batch:
            for L in flush(batch):
                doclens.append(L)
                total += L
            batch = []
    if batch:
        for L in flush(batch):
            doclens.append(L)
            total += L

    doclens = np.asarray(doclens, dtype=np.int32)
    pids = np.asarray(pids, dtype=object)
    avg = total / max(len(doclens), 1)
    log("[OK] pass1 done: docs={} total_tokens={} avg_tokens={:.1f} ({:.1f}s)".format(
        len(doclens), total, avg, time.time() - t0))
    return pids, doclens, int(total)


def print_estimate(total_tokens, dim):
    gib = lambda b: b / (1024 ** 3)
    log("[EST] raw fp16 ({}d)            : {:.1f} GiB".format(dim, gib(total_tokens * dim * 2)))
    log("[EST] raw int8 ({}d)            : {:.1f} GiB".format(dim, gib(total_tokens * dim * 1)))
    log("[EST] ColBERTv2 residual (20-36 B/tok): {:.1f} - {:.1f} GiB".format(
        gib(total_tokens * 20), gib(total_tokens * 36)))
    log("[EST] FAISS IVFPQ index (m=64, 64 B/tok): {:.1f} GiB".format(gib(total_tokens * 64)))
    log("[EST] tok2pid int32                  : {:.1f} GiB".format(gib(total_tokens * 4)))


# ---------------------------------------------------------------------------
# Model: load BGE and truncate encoder so last_hidden_state == L{layer}
# ---------------------------------------------------------------------------
def load_model(name, layer, device):
    import torch
    from transformers import AutoModel
    model = AutoModel.from_pretrained(name)
    # Truncate to the first `layer` transformer blocks. For a BERT-style model the
    # output of block index (layer-1) is the 1-indexed L{layer} representation.
    model.encoder.layer = torch.nn.ModuleList(list(model.encoder.layer[:layer]))
    model.config.num_hidden_layers = layer
    model.eval().half().to(device)
    log("[OK] loaded {} truncated to {} layers (last_hidden_state == L{})".format(name, layer, layer))
    return model


def encode_tokens(model, tokenizer, texts, maxlen, device):
    """Return (hidden, mask): hidden (B,T,768) fp16, mask (B,T) bool of real tokens."""
    import torch
    enc = tokenizer(texts, truncation=True, max_length=maxlen, padding=True, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
    hidden = out.last_hidden_state            # (B,T,768) == L{layer}
    mask = enc["attention_mask"].bool()       # (B,T)
    return hidden, mask


# ---------------------------------------------------------------------------
# Fit PCA on a sample of L10 token vectors (unsupervised 768 -> proj_dim)
# ---------------------------------------------------------------------------
def fit_pca(model, tokenizer, args, device):
    import torch  # noqa: F401  (kept for clarity / parity with encode path)
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(args.seed)
    buf = []
    collected = 0
    seen_docs = 0
    batch = []

    def flush(texts):
        nonlocal collected
        hidden, mask = encode_tokens(model, tokenizer, texts, args.doc_maxlen, device)
        toks = hidden[mask].float().cpu().numpy()   # (sumL,768)
        buf.append(toks)
        collected += toks.shape[0]

    for pid, content in iter_corpus(args.corpus, args.max_docs):
        batch.append(content)
        seen_docs += 1
        if len(batch) >= args.enc_batch:
            flush(batch)
            batch = []
            if collected >= args.pca_tokens or seen_docs >= args.pca_docs:
                break
    if batch and collected < args.pca_tokens and seen_docs < args.pca_docs:
        flush(batch)

    X = np.concatenate(buf, axis=0)
    if X.shape[0] > args.pca_tokens:
        idx = rng.choice(X.shape[0], args.pca_tokens, replace=False)
        X = X[idx]
    log("fitting PCA on {} token vectors ...".format(X.shape[0]))
    pca = PCA(n_components=args.proj_dim, svd_solver="randomized", random_state=args.seed)
    pca.fit(X)
    evr = float(pca.explained_variance_ratio_.sum())
    log("[OK] PCA fit done, explained_variance_ratio_sum={:.4f}".format(evr))
    if evr < 0.6:
        log("[WARN] PCA retains <60% variance at {}d; expect MaxSim quality drop vs full 768d".format(args.proj_dim))
    return pca.mean_.astype(np.float32), pca.components_.astype(np.float32)  # mean (768,), comp (proj_dim,768)


# ---------------------------------------------------------------------------
# Pass 2: encode all docs, project + normalize, write to memmap in doc order
# ---------------------------------------------------------------------------
def pass2(model, tokenizer, args, device, pids, doclens, total_tokens, mean, comp):
    import torch

    os.makedirs(args.out_dir, exist_ok=True)
    emb_path = os.path.join(args.out_dir, "embeddings.f16.mmap")
    emb = np.memmap(emb_path, dtype=np.float16, mode="w+", shape=(total_tokens, args.proj_dim))

    mean_t = torch.from_numpy(mean).to(device).half()                       # (768,)
    comp_t = torch.from_numpy(comp).to(device).half().t().contiguous()      # (768, proj_dim)

    cursor = 0
    batch = []
    done = 0
    t0 = time.time()

    def flush(texts):
        nonlocal cursor
        hidden, mask = encode_tokens(model, tokenizer, texts, args.doc_maxlen, device)
        flat = hidden[mask]                          # (sumL,768) doc-major order
        flat = (flat - mean_t) @ comp_t              # (sumL, proj_dim)
        flat = torch.nn.functional.normalize(flat.float(), dim=-1).half()
        arr = flat.cpu().numpy()
        emb[cursor:cursor + arr.shape[0]] = arr
        cursor += arr.shape[0]

    for pid, content in iter_corpus(args.corpus, args.max_docs):
        batch.append(content)
        done += 1
        if len(batch) >= args.enc_batch:
            flush(batch)
            batch = []
            if done % (args.enc_batch * 50) == 0:
                rate = done / max(time.time() - t0, 1e-6)
                log("encoded {}/{} docs ({:.0f} docs/s)".format(done, len(doclens), rate))
    if batch:
        flush(batch)

    emb.flush()
    offsets = np.zeros(len(doclens) + 1, dtype=np.int64)
    np.cumsum(doclens, out=offsets[1:])
    assert int(offsets[-1]) == cursor == total_tokens, \
        "token count mismatch: offsets={} cursor={} total={}".format(int(offsets[-1]), cursor, total_tokens)

    np.save(os.path.join(args.out_dir, "doclens.npy"), doclens)
    np.save(os.path.join(args.out_dir, "offsets.npy"), offsets)
    np.save(os.path.join(args.out_dir, "pids.npy"), pids)
    np.savez(os.path.join(args.out_dir, "proj.npz"), mean=mean, components=comp)
    meta = {
        "model": args.model,
        "layer": args.layer,
        "proj_dim": args.proj_dim,
        "doc_maxlen": args.doc_maxlen,
        "n_docs": int(len(doclens)),
        "total_tokens": int(total_tokens),
        "avg_tokens": float(total_tokens / max(len(doclens), 1)),
    }
    with open(os.path.join(args.out_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    log("[OK] pass2 done: wrote {} token vectors in {:.1f}s".format(total_tokens, time.time() - t0))


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    pids, doclens, total = pass1(args, tokenizer)
    print_estimate(total, args.proj_dim)
    if args.dry_run:
        log("[OK] dry-run complete (no GPU forward performed)")
        return

    model = load_model(args.model, args.layer, args.device)
    if args.proj_from:
        pz = np.load(args.proj_from)
        mean, comp = pz["mean"].astype(np.float32), pz["components"].astype(np.float32)
        assert comp.shape == (args.proj_dim, 768), \
            "proj components shape {} != ({}, 768)".format(comp.shape, args.proj_dim)
        log("[OK] loaded projection from {} (skipping PCA)".format(args.proj_from))
    else:
        mean, comp = fit_pca(model, tokenizer, args, args.device)
    pass2(model, tokenizer, args, args.device, pids, doclens, total, mean, comp)


if __name__ == "__main__":
    main()
