#!/usr/bin/env python3
"""
train_proj.py - E3: learn a supervised linear projection 768 -> proj_dim for the
frozen BGE L10 token stream, to replace the unsupervised PCA head.

Idea (matches the "KL geometry distillation" direction):
  - Teacher: full 768-dim L10 token MaxSim (the geometry you already measured at 0.5972).
  - Student: the same frozen L10 tokens projected by a trainable linear head P (768 -> proj_dim),
             L2-normalized, scored with MaxSim. P is the ONLY trainable parameter set.
  - Per batch of (query, positive) pairs we build a B x B MaxSim matrix; the diagonal is the
    positive, off-diagonal entries are in-batch negatives.
  - Loss = KL( softmax(teacher_row / T) || softmax(student_row / T) )           (geometry distill)
         + infonce_weight * CrossEntropy(student_scores, diagonal_labels)        (direct retrieval)

The head is LINEAR on purpose so it plugs straight into encode_l10.py via --proj-from
(encode applies (x - mean) @ components.T then normalizes). We save mean=0, components=P.weight,
so the stored format is identical to the PCA head and the rest of the pipeline is unchanged.

Training data is HotpotQA's own train split (qrels/train.tsv) + corpus.jsonl already on disk;
nothing external is needed. Negatives are in-batch; hard negatives are a noted future extension.

Usage:
  python train_proj.py --corpus hotpotqa\\corpus.jsonl --queries hotpotqa\\queries.jsonl \
      --qrels hotpotqa\\qrels\\train.tsv --model bge-base-en-v1.5 \
      --proj-dim 128 --out distilled_proj_128.npz --epochs 2 --batch 32

ASCII-only by design.
"""

import argparse
import json
import os
import time

import numpy as np

from encode_l10 import log, load_model


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--queries", required=True)
    p.add_argument("--qrels", required=True, help="TRAIN qrels tsv (query-id corpus-id score)")
    p.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    p.add_argument("--layer", type=int, default=10)
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--out", required=True, help="output npz (mean + components), feed to encode --proj-from")
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--temp", type=float, default=1.0, help="distillation temperature")
    p.add_argument("--infonce-weight", type=float, default=1.0)
    p.add_argument("--doc-maxlen", type=int, default=180)
    p.add_argument("--query-maxlen", type=int, default=32)
    p.add_argument("--max-train-q", type=int, default=0, help="0 = all train queries; else cap")
    p.add_argument("--query-instruction", default="")
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=50)
    return p.parse_args()


def encode_l10_tokens(model, tok, texts, maxlen, device):
    """Return (hidden, mask): hidden (B,T,768) fp32, mask (B,T) float {0,1}. No grad through BGE."""
    import torch
    enc = tok(texts, truncation=True, max_length=maxlen, padding=True, return_tensors="pt")
    enc = {k: v.to(device) for k, v in enc.items()}
    with torch.no_grad():
        out = model(**enc)
    hidden = out.last_hidden_state.float()        # (B,T,768)
    mask = enc["attention_mask"].float()          # (B,T)
    return hidden, mask


def maxsim_matrix(Hq, mq, Hd, md, P=None):
    """Full B_q x B_d MaxSim matrix with padding masks.

    Hq (Bq,Tq,768), mq (Bq,Tq); Hd (Bd,Td,768), md (Bd,Td).
    If P is None -> teacher (use raw 768 tokens). Else student -> project then normalize.
    MaxSim(i,j) = sum_t [ mq_it * max_s (qi_t . dj_s) ], with padded doc tokens masked out.
    """
    import torch
    import torch.nn.functional as F
    if P is None:
        Qn = F.normalize(Hq, dim=-1)
        Dn = F.normalize(Hd, dim=-1)
    else:
        Qn = F.normalize(P(Hq), dim=-1)           # (Bq,Tq,d)
        Dn = F.normalize(P(Hd), dim=-1)           # (Bd,Td,d)
    # token-token sims across all query/doc pairs: (Bq,Tq,Bd,Td)
    sims = torch.einsum("itk,jsk->itjs", Qn, Dn)
    # mask padded doc tokens before max over s
    dmask = md[None, None, :, :].bool()           # (1,1,Bd,Td)
    sims = sims.masked_fill(~dmask, float("-inf"))
    tok_max = sims.max(dim=-1).values             # (Bq,Tq,Bd) max over doc tokens
    tok_max = tok_max.masked_fill(~mq[:, :, None].bool(), 0.0)  # zero padded query tokens
    scores = tok_max.sum(dim=1)                   # (Bq,Bd) sum over query tokens
    return scores


def build_pairs(qrels_path, queries_path, corpus_path, max_train_q, instruction):
    """Build (query_text, positive_text) pairs from train qrels; load only needed texts."""
    qrels = {}
    with open(qrels_path, encoding="utf-8") as f:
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
            if int(score) > 0:
                qrels.setdefault(qid, []).append(cid)
    qids = list(qrels.keys())
    if max_train_q:
        qids = qids[:max_train_q]
    qid_set = set(qids)
    need_pids = set(c for q in qids for c in qrels[q])
    log("train queries={} unique positive passages={}".format(len(qids), len(need_pids)))

    qtext = {}
    with open(queries_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            qid = str(o["_id"])
            if qid in qid_set:
                qtext[qid] = (instruction + (o.get("text", "") or "")).strip()

    ptext = {}
    with open(corpus_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            pid = str(o.get("_id", o.get("id", "")))
            if pid in need_pids:
                title = o.get("title", "") or ""
                text = o.get("text", "") or ""
                ptext[pid] = (title + " " + text).strip() if title else text.strip()

    pairs = []
    for qid in qids:
        if qid not in qtext:
            continue
        for cid in qrels[qid]:
            if cid in ptext:
                pairs.append((qtext[qid], ptext[cid]))
    log("[OK] built {} (query, positive) training pairs".format(len(pairs)))
    return pairs


def main():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    args = parse_args()
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    model = load_model(args.model, args.layer, args.device)   # frozen, fp16, truncated to L10
    for p in model.parameters():
        p.requires_grad_(False)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model)

    pairs = build_pairs(args.qrels, args.queries, args.corpus, args.max_train_q, args.query_instruction)
    if not pairs:
        raise SystemExit("no training pairs built; check qrels/queries/corpus paths")

    P = nn.Linear(768, args.proj_dim, bias=False).to(args.device)
    nn.init.orthogonal_(P.weight)                              # sane start for a projection
    opt = torch.optim.AdamW(P.parameters(), lr=args.lr)

    n = len(pairs)
    step = 0
    t0 = time.time()
    for epoch in range(args.epochs):
        order = rng.permutation(n)
        running = 0.0
        for s in range(0, n, args.batch):
            idx = order[s:s + args.batch]
            if len(idx) < 2:
                continue                                       # need >=2 for in-batch negatives
            qtexts = [pairs[i][0] for i in idx]
            dtexts = [pairs[i][1] for i in idx]
            Hq, mq = encode_l10_tokens(model, tok, qtexts, args.query_maxlen, args.device)
            Hd, md = encode_l10_tokens(model, tok, dtexts, args.doc_maxlen, args.device)

            with torch.no_grad():
                teacher = maxsim_matrix(Hq, mq, Hd, md, P=None)            # (B,B) full-768
            student = maxsim_matrix(Hq, mq, Hd, md, P=P)                   # (B,B) projected

            T = args.temp
            t_logp = F.log_softmax(teacher / T, dim=1)
            s_logp = F.log_softmax(student / T, dim=1)
            loss_kl = F.kl_div(s_logp, t_logp, reduction="batchmean", log_target=True) * (T * T)
            labels = torch.arange(student.shape[0], device=student.device)
            loss_ce = F.cross_entropy(student, labels)
            loss = loss_kl + args.infonce_weight * loss_ce

            opt.zero_grad()
            loss.backward()
            opt.step()

            running += float(loss.item())
            step += 1
            if step % args.log_every == 0:
                log("epoch {} step {} loss={:.4f} (kl={:.4f} ce={:.4f}) {:.0f}s".format(
                    epoch, step, running / args.log_every, float(loss_kl), float(loss_ce),
                    time.time() - t0))
                running = 0.0

    mean = np.zeros(768, dtype=np.float32)
    comp = P.weight.detach().cpu().numpy().astype(np.float32)  # (proj_dim, 768)
    np.savez(args.out, mean=mean, components=comp)
    log("[OK] saved distilled projection to {} (components {})".format(args.out, comp.shape))
    log("    next: python encode_l10.py --corpus ... --out-dir index_distill --proj-dim {} --proj-from {}".format(
        args.proj_dim, args.out))


if __name__ == "__main__":
    main()
