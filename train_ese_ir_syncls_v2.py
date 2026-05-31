#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Train ESE-IR-SynCLS v2: selection-distilled single-vector synthetic CLS for L10.

What changed vs v1 (and why)
-----------------------------
The single-vector score is a weighted sum over ALL token pairs:

    c_q . c_d = sum_i sum_j alpha_i beta_j (q_i . d_j)

MaxSim is a sum of per-query-token MAX:

    sum_i max_j (qhat_i . dhat_j)

A single vector approximates MaxSim only when the pooling weights concentrate on
the tokens that WOULD be the argmax matches. v1 used InfoNCE only, which puts no
direct pressure on the attention weights, so the pooler tends to collapse toward
mean pooling (a flat all-pairs sum dominated by background) and lands near the
mean/IDF-mean baseline.

v2 adds SELECTION DISTILLATION: the L10 token MaxSim teacher tells the pooler
WHICH tokens to gather. For the positive pair (q, p) we compute, per doc token j,
the (soft) frequency that j is the argmax match of q's tokens, and push the doc
pooler's attention distribution toward that target. This is the correct way to
use the multi-vector signal as a teacher for a single-vector student: we distill
the SELECTION, not the score (score distillation hits the single-vector ceiling).

This script stays single-vector and single-vector-deployable: one vector per
query/passage, storage identical to a standard dense retriever.

Built-in detection (logged every step / log_every; no extra data, batch-level)
------------------------------------------------------------------------------
  attn_entropy_doc : normalized attention entropy of the DOC pooler.
                     ~1.0 => uniform => collapsed to mean. Lower => selective.
  cos_to_uniform_doc : cosine(attention-pooled, uniform-pooled) for the doc.
                     ~1.0 => attention does nothing => collapsed to mean.
  sel_align_doc    : overlap sum_j student_beta_j * teacher_t_j over doc tokens.
                     Rises as the pooler learns the teacher's selection.
  info_nce / acc   : in-batch retrieval signal.
  teacher_margin   : L10 token MaxSim(pos) - MaxSim(neg). Sanity that L10 separates.

Training data
-------------
Default is the MS MARCO CE bucket cache (recommended: the allsrc version). We do
NOT mix FEVER / TriviaQA here: their query/doc length profiles differ sharply
from MS MARCO and HotpotQA and (per prior runs) dilute the IR signal at scale.
Bucket format: {text/query, positive, pos_score, hard_negs/medium_negs/easy_negs}.
Triplet format is also supported.
"""

from __future__ import annotations

import argparse
import gzip
import json
import logging
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup


LOGGER = logging.getLogger("ese_ir_syncls_v2")


@dataclass
class Batch:
    queries: List[str]
    positives: List[str]
    negatives: List[str]
    pos_scores: Optional[torch.Tensor]
    neg_scores: Optional[torch.Tensor]


class JsonlTripletDataset(Dataset):
    """Lazy JSONL dataset for CE bucket-cache or static triplets (same as v1)."""

    def __init__(
        self,
        path: str,
        data_format: str = "auto",
        max_samples: Optional[int] = None,
        hard_prob: float = 1.0,
        medium_prob: float = 0.0,
        easy_prob: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.path = str(path)
        self.data_format = data_format
        self.hard_prob = hard_prob
        self.medium_prob = medium_prob
        self.easy_prob = easy_prob
        self.base_seed = seed
        self.rng = random.Random(seed)

        if self.path.endswith(".gz"):
            LOGGER.warning("Loading gzip JSONL into memory: %s", self.path)
            self.rows: Optional[List[str]] = []
            with gzip.open(self.path, "rt", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if max_samples is not None and i >= max_samples:
                        break
                    if line.strip():
                        self.rows.append(line)
            self.offsets = None
        else:
            self.rows = None
            self.offsets: List[int] = []
            with open(self.path, "rb") as f:
                while True:
                    if max_samples is not None and len(self.offsets) >= max_samples:
                        break
                    offset = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if line.strip():
                        self.offsets.append(offset)

        n = len(self.rows) if self.rows is not None else len(self.offsets)
        if n == 0:
            raise ValueError(f"No samples found in {self.path}")
        LOGGER.info("Loaded dataset index: path=%s samples=%d format=%s", self.path, n, self.data_format)

    def reseed_for_worker(self, worker_id: int) -> None:
        self.rng = random.Random(self.base_seed + 1000 * (worker_id + 1))

    def __len__(self) -> int:
        return len(self.rows) if self.rows is not None else len(self.offsets)

    def _read_line(self, idx: int) -> str:
        if self.rows is not None:
            return self.rows[idx]
        assert self.offsets is not None
        with open(self.path, "rb") as f:
            f.seek(self.offsets[idx])
            return f.readline().decode("utf-8")

    @staticmethod
    def _get_text(obj: Dict[str, Any], *keys: str) -> Optional[str]:
        for key in keys:
            val = obj.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

    def _infer_format(self, obj: Dict[str, Any]) -> str:
        if self.data_format != "auto":
            return self.data_format
        if any(k in obj for k in ("hard_negs", "medium_negs", "easy_negs")):
            return "bucket"
        return "triplet"

    def _choose_bucket_negative(self, obj: Dict[str, Any]) -> Tuple[str, Optional[float]]:
        buckets = [
            ("hard_negs", self.hard_prob),
            ("medium_negs", self.medium_prob),
            ("easy_negs", self.easy_prob),
        ]
        total = sum(max(0.0, p) for _, p in buckets)
        if total <= 0:
            buckets = [("hard_negs", 1.0), ("medium_negs", 0.0), ("easy_negs", 0.0)]
            total = 1.0

        r = self.rng.random() * total
        cumsum = 0.0
        chosen = "hard_negs"
        for name, prob in buckets:
            cumsum += max(0.0, prob)
            if r <= cumsum:
                chosen = name
                break

        ordered = [chosen, "hard_negs", "medium_negs", "easy_negs"]
        seen = set()
        for name in ordered:
            if name in seen:
                continue
            seen.add(name)
            negs = obj.get(name) or []
            if negs:
                neg = self.rng.choice(negs)
                text = self._get_text(neg, "text", "passage", "contents")
                if text is not None:
                    score = neg.get("score", neg.get("neg_score"))
                    return text, float(score) if score is not None else None
        raise ValueError("Bucket sample has no usable negative text.")

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        line = self._read_line(idx)
        obj = json.loads(line)
        fmt = self._infer_format(obj)

        if fmt == "bucket":
            query = self._get_text(obj, "text", "query", "question")
            positive = self._get_text(obj, "positive", "pos", "positive_text")
            if query is None or positive is None:
                raise ValueError(f"Invalid bucket sample at idx={idx}: missing query/positive")
            negative, neg_score = self._choose_bucket_negative(obj)
            pos_score = obj.get("pos_score")
            return {
                "query": query,
                "positive": positive,
                "negative": negative,
                "pos_score": float(pos_score) if pos_score is not None else None,
                "neg_score": neg_score,
            }

        if fmt == "triplet":
            query = self._get_text(obj, "text", "query", "question")
            positive = self._get_text(obj, "positive", "pos", "positive_text", "answer")
            negative = self._get_text(obj, "negative", "neg", "negative_text")
            if query is None or positive is None or negative is None:
                raise ValueError(f"Invalid triplet sample at idx={idx}: missing query/positive/negative")
            pos_score = obj.get("pos_score")
            neg_score = obj.get("neg_score")
            return {
                "query": query,
                "positive": positive,
                "negative": negative,
                "pos_score": float(pos_score) if pos_score is not None else None,
                "neg_score": float(neg_score) if neg_score is not None else None,
            }

        raise ValueError(f"Unknown data format: {fmt}")


class TripletCollator:
    def __call__(self, examples: List[Dict[str, Any]]) -> Batch:
        queries = [ex["query"] for ex in examples]
        positives = [ex["positive"] for ex in examples]
        negatives = [ex["negative"] for ex in examples]
        has_scores = all(ex.get("pos_score") is not None and ex.get("neg_score") is not None for ex in examples)
        if has_scores:
            pos_scores = torch.tensor([float(ex["pos_score"]) for ex in examples], dtype=torch.float32)
            neg_scores = torch.tensor([float(ex["neg_score"]) for ex in examples], dtype=torch.float32)
        else:
            pos_scores = None
            neg_scores = None
        return Batch(queries, positives, negatives, pos_scores, neg_scores)


def _worker_init_fn(worker_id: int) -> None:
    info = torch.utils.data.get_worker_info()
    if info is not None and hasattr(info.dataset, "reseed_for_worker"):
        info.dataset.reseed_for_worker(worker_id)


class SelectiveSyntheticCLSPooler(nn.Module):
    """Single-vector synthetic CLS from non-CLS tokens, with diagnostics hooks."""

    def __init__(
        self,
        hidden_size: int = 768,
        output_size: int = 768,
        attn_hidden_size: int = 256,
        dropout: float = 0.1,
        attn_temperature: float = 1.0,
        post_mlp: bool = False,
    ) -> None:
        super().__init__()
        self.attn_temperature = attn_temperature
        self.input_ln = nn.LayerNorm(hidden_size)
        self.value_proj = nn.Linear(hidden_size, output_size, bias=False)
        self.attn = nn.Sequential(
            nn.Linear(hidden_size, attn_hidden_size),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(attn_hidden_size, 1, bias=False),
        )
        # Optional small nonlinearity (residual so init stays close to v1 behavior).
        self.post_mlp = None
        if post_mlp:
            self.post_mlp = nn.Sequential(
                nn.Linear(output_size, output_size),
                nn.GELU(),
                nn.Linear(output_size, output_size),
            )
        self.output_ln = nn.LayerNorm(output_size)

    def _values_weights(self, hidden: torch.Tensor, token_mask: torch.Tensor):
        if token_mask.dtype != torch.bool:
            token_mask = token_mask.bool()
        if not token_mask.any(dim=1).all():
            token_mask = token_mask.clone()
            missing = ~token_mask.any(dim=1)
            token_mask[missing, 1] = True
        x = self.input_ln(hidden)
        values = self.value_proj(x)
        logits = self.attn(x).squeeze(-1) / max(self.attn_temperature, 1e-6)
        logits = logits.masked_fill(~token_mask, torch.finfo(logits.dtype).min)
        weights = F.softmax(logits, dim=-1)
        return values, weights, token_mask

    def _finish(self, pooled: torch.Tensor) -> torch.Tensor:
        if self.post_mlp is not None:
            pooled = pooled + self.post_mlp(pooled)
        pooled = self.output_ln(pooled)
        return F.normalize(pooled, p=2, dim=-1)

    def forward(self, hidden: torch.Tensor, token_mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        values, weights, _ = self._values_weights(hidden, token_mask)
        pooled = torch.sum(weights.unsqueeze(-1) * values, dim=1)
        return self._finish(pooled), weights

    @torch.no_grad()
    def cos_to_uniform_mean(self, hidden: torch.Tensor, token_mask: torch.Tensor) -> torch.Tensor:
        """Diagnostic: cosine(attention-pooled, uniform-pooled). ~1 => collapsed to mean."""
        values, weights, token_mask = self._values_weights(hidden, token_mask)
        attn_pooled = self._finish(torch.sum(weights.unsqueeze(-1) * values, dim=1))
        m = token_mask.float()
        denom = m.sum(dim=1, keepdim=True).clamp_min(1.0)
        uni_w = m / denom
        uni_pooled = self._finish(torch.sum(uni_w.unsqueeze(-1) * values, dim=1))
        return F.cosine_similarity(attn_pooled.float(), uni_pooled.float(), dim=-1)


class SynCLSModel(nn.Module):
    def __init__(
        self,
        encoder_name_or_path: str,
        target_layer: int = 10,
        pooler_output_size: int = 768,
        pooler_attn_hidden_size: int = 256,
        dropout: float = 0.1,
        attn_temperature: float = 1.0,
        separate_query_doc_pooler: bool = True,
        post_mlp: bool = False,
        trust_remote_code: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = AutoModel.from_pretrained(encoder_name_or_path, trust_remote_code=trust_remote_code)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False

        hidden_size = int(self.encoder.config.hidden_size)
        self.target_layer = target_layer
        self.hidden_size = hidden_size
        self.post_mlp = post_mlp
        self.query_pooler = SelectiveSyntheticCLSPooler(
            hidden_size, pooler_output_size, pooler_attn_hidden_size, dropout, attn_temperature, post_mlp
        )
        self.doc_pooler = (
            SelectiveSyntheticCLSPooler(
                hidden_size, pooler_output_size, pooler_attn_hidden_size, dropout, attn_temperature, post_mlp
            )
            if separate_query_doc_pooler
            else self.query_pooler
        )
        self.separate_query_doc_pooler = separate_query_doc_pooler

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        modules = [self.query_pooler]
        if self.separate_query_doc_pooler:
            modules.append(self.doc_pooler)
        for module in modules:
            yield from module.parameters()

    def encode_all_layers(self, input_ids, attention_mask, amp_dtype=None):
        with torch.no_grad():
            if amp_dtype is not None and input_ids.is_cuda:
                with torch.amp.autocast(device_type="cuda", dtype=amp_dtype):
                    return self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                        output_hidden_states=True, return_dict=True)
            return self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                                output_hidden_states=True, return_dict=True)


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def configure_logging(output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(os.path.join(output_dir, "train.log"), encoding="utf-8")],
    )


def get_amp_dtype(name: str) -> Optional[torch.dtype]:
    return {"none": None, "bf16": torch.bfloat16, "fp16": torch.float16}[name]


def make_content_mask(input_ids, attention_mask, tokenizer) -> torch.Tensor:
    """Usable non-CLS content tokens; excludes pad/cls/sep."""
    mask = attention_mask.bool()
    for tok_id in (tokenizer.pad_token_id, tokenizer.cls_token_id, tokenizer.sep_token_id):
        if tok_id is not None:
            mask = mask & (input_ids != int(tok_id))
    return mask


def maxsim_pair_scores(q_hidden, d_hidden, q_mask, d_mask) -> torch.Tensor:
    """ColBERT-style pairwise L10 MaxSim for aligned pairs. Returns [B]."""
    q = F.normalize(q_hidden.float(), p=2, dim=-1)
    d = F.normalize(d_hidden.float(), p=2, dim=-1)
    sim = torch.bmm(q, d.transpose(1, 2))
    sim = sim.masked_fill(~d_mask[:, None, :].bool(), torch.finfo(sim.dtype).min)
    max_per_qtok = sim.max(dim=-1).values
    max_per_qtok = max_per_qtok.masked_fill(~q_mask.bool(), 0.0)
    denom = q_mask.sum(dim=-1).clamp_min(1).to(max_per_qtok.dtype)
    return max_per_qtok.sum(dim=-1) / denom


def info_nce_loss(q, pos, neg, temperature) -> Tuple[torch.Tensor, torch.Tensor]:
    docs = torch.cat([pos, neg], dim=0)
    logits = torch.matmul(q, docs.transpose(0, 1)) / temperature
    labels = torch.arange(q.size(0), device=q.device)
    loss = F.cross_entropy(logits.float(), labels)
    with torch.no_grad():
        acc = (logits.argmax(dim=-1) == labels).float().mean()
    return loss, acc


def l12_anchor_loss(q_syn, p_syn, n_syn, q_l12, p_l12, n_l12, anchor_negatives=False) -> torch.Tensor:
    q_l12 = F.normalize(q_l12, p=2, dim=-1)
    p_l12 = F.normalize(p_l12, p=2, dim=-1)
    losses = [1.0 - F.cosine_similarity(q_syn, q_l12, dim=-1).mean(),
              1.0 - F.cosine_similarity(p_syn, p_l12, dim=-1).mean()]
    if anchor_negatives:
        n_l12 = F.normalize(n_l12, p=2, dim=-1)
        losses.append(1.0 - F.cosine_similarity(n_syn, n_l12, dim=-1).mean())
    return torch.stack(losses).mean()


def selection_target(q_hidden, d_hidden, q_mask, d_mask, sel_temperature=0.1, topk=0) -> torch.Tensor:
    """Teacher selection distribution over DOC tokens from L10 MaxSim argmax.

    For each doc token j, how much of q's tokens select j as their best match.
    Returns [B, Sd], detached, sums to 1 over valid doc tokens.
    If topk>0, keep only the top-k highest-mass doc tokens (HARD teacher) and renormalize
    -- use this when the soft teacher is near-uniform (high teacher_sel_entropy).
    """
    with torch.no_grad():
        d_mask_b = d_mask.bool()
        if not d_mask_b.any(dim=1).all():
            d_mask_b = d_mask_b.clone()
            d_mask_b[~d_mask_b.any(dim=1), 1] = True
        q = F.normalize(q_hidden.float(), p=2, dim=-1)
        d = F.normalize(d_hidden.float(), p=2, dim=-1)
        sim = torch.bmm(q, d.transpose(1, 2))  # [B, Sq, Sd]
        sim = sim.masked_fill(~d_mask_b[:, None, :], float("-inf"))
        sel = F.softmax(sim / max(sel_temperature, 1e-6), dim=-1)  # soft argmax over doc tokens
        qm = q_mask.float()[:, :, None]
        sel = sel * qm
        denom = qm.sum(dim=1).clamp_min(1.0)  # [B, 1]
        t = sel.sum(dim=1) / denom  # [B, Sd]
        t = t.masked_fill(~d_mask_b, 0.0)
        if topk and topk > 0:
            k = min(int(topk), t.size(1))
            kth = t.topk(k, dim=-1).values[:, -1:]  # [B,1] = k-th largest mass per row
            t = t.masked_fill(t < kth, 0.0)
        t = t / t.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    return t


def selection_distill_loss(student_weights, teacher_t, mask) -> torch.Tensor:
    """Cross-entropy pushing student attention toward teacher selection (KL up to const)."""
    s = student_weights.float().clamp_min(1e-9).log()
    ce = -(teacher_t * s).masked_fill(~mask.bool(), 0.0).sum(dim=-1)
    return ce.mean()


def selection_overlap(student_weights, teacher_t, mask) -> torch.Tensor:
    """Diagnostic overlap sum_j beta_j * t_j over valid tokens. Rises with alignment."""
    ov = (student_weights.float() * teacher_t).masked_fill(~mask.bool(), 0.0).sum(dim=-1)
    return ov.mean()


def attention_entropy(weights, mask) -> torch.Tensor:
    """Normalized attention entropy in [0, 1]. ~1 => uniform => collapsed."""
    w = weights.float().clamp_min(1e-8)
    ent = -(w * w.log()).masked_fill(~mask.bool(), 0.0).sum(dim=-1)
    denom = mask.sum(dim=-1).clamp_min(2).float().log()
    return (ent / denom).mean()


def prefix_texts(texts, prefix) -> List[str]:
    return texts if not prefix else [prefix + t for t in texts]


def save_checkpoint(model, tokenizer, output_dir, step, args) -> None:
    ckpt_dir = os.path.join(output_dir, f"checkpoint-{step}")
    os.makedirs(ckpt_dir, exist_ok=True)
    state = {
        "step": step,
        "target_layer": model.target_layer,
        "hidden_size": model.hidden_size,
        "separate_query_doc_pooler": model.separate_query_doc_pooler,
        "post_mlp": model.post_mlp,
        "query_pooler": model.query_pooler.state_dict(),
        "doc_pooler": None if not model.separate_query_doc_pooler else model.doc_pooler.state_dict(),
        "args": vars(args),
    }
    torch.save(state, os.path.join(ckpt_dir, "syncls_pooler.pt"))
    tokenizer.save_pretrained(ckpt_dir)
    with open(os.path.join(ckpt_dir, "training_args.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, indent=2, ensure_ascii=False)
    LOGGER.info("[OK] Saved checkpoint: %s", ckpt_dir)


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    configure_logging(args.output_dir)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    LOGGER.info("Device: %s", device)
    LOGGER.info("Args: %s", json.dumps(vars(args), indent=2, ensure_ascii=False))

    separate = not args.share_pooler

    tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path, use_fast=True, trust_remote_code=args.trust_remote_code)
    dataset = JsonlTripletDataset(
        path=args.train_path, data_format=args.data_format, max_samples=args.max_samples,
        hard_prob=args.hard_prob, medium_prob=args.medium_prob, easy_prob=args.easy_prob, seed=args.seed,
    )
    dataloader = DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, collate_fn=TripletCollator(), drop_last=True, worker_init_fn=_worker_init_fn,
    )

    model = SynCLSModel(
        encoder_name_or_path=args.model_name_or_path, target_layer=args.target_layer,
        pooler_output_size=args.pooler_output_size, pooler_attn_hidden_size=args.pooler_attn_hidden_size,
        dropout=args.dropout, attn_temperature=args.attn_temperature,
        separate_query_doc_pooler=separate, post_mlp=args.post_mlp, trust_remote_code=args.trust_remote_code,
    ).to(device)
    model.encoder.eval()
    model.query_pooler.train()
    if separate:
        model.doc_pooler.train()

    params = list(model.trainable_parameters())
    LOGGER.info("Trainable params: %d tensors, %d elements", len(params), sum(p.numel() for p in params))
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    total_steps = args.max_steps if args.max_steps > 0 else math.ceil(len(dataloader) / max(1, args.grad_accum_steps)) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio) if args.warmup_steps < 0 else args.warmup_steps
    scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    amp_dtype = get_amp_dtype(args.amp_dtype)
    scaler = torch.amp.GradScaler("cuda", enabled=(args.amp_dtype == "fp16" and device.type == "cuda"))

    metrics_path = os.path.join(args.output_dir, "train_metrics.jsonl")
    global_step = 0
    optimizer.zero_grad(set_to_none=True)
    running: Dict[str, float] = {}
    start_time = time.time()

    while global_step < total_steps:
        for batch_idx, batch in enumerate(dataloader):
            if global_step >= total_steps:
                break
            bsz = len(batch.queries)
            all_texts = (
                prefix_texts(batch.queries, args.query_prefix)
                + prefix_texts(batch.positives, args.doc_prefix)
                + prefix_texts(batch.negatives, args.doc_prefix)
            )
            encoded = tokenizer(all_texts, padding=True, truncation=True, max_length=args.max_length, return_tensors="pt")
            input_ids = encoded["input_ids"].to(device, non_blocking=True)
            attention_mask = encoded["attention_mask"].to(device, non_blocking=True)
            content_mask = make_content_mask(input_ids, attention_mask, tokenizer)

            outputs = model.encode_all_layers(input_ids, attention_mask, amp_dtype=amp_dtype)
            hidden_states = outputs.hidden_states
            if args.target_layer >= len(hidden_states):
                raise ValueError(f"target_layer={args.target_layer} but model returned {len(hidden_states)-1} layers.")
            h_l = hidden_states[args.target_layer].detach()
            h_12 = hidden_states[-1].detach()

            q_h, p_h, n_h = h_l[:bsz], h_l[bsz:2 * bsz], h_l[2 * bsz:]
            q_h12, p_h12, n_h12 = h_12[:bsz, 0], h_12[bsz:2 * bsz, 0], h_12[2 * bsz:, 0]
            q_mask, p_mask, n_mask = content_mask[:bsz], content_mask[bsz:2 * bsz], content_mask[2 * bsz:]

            with torch.amp.autocast(device_type="cuda", dtype=amp_dtype, enabled=(amp_dtype is not None and device.type == "cuda")):
                q_syn, q_attn = model.query_pooler(q_h, q_mask)
                p_syn, p_attn = model.doc_pooler(p_h, p_mask)
                n_syn, n_attn = model.doc_pooler(n_h, n_mask)

                loss_info, acc = info_nce_loss(q_syn, p_syn, n_syn, args.info_nce_temperature)
                loss = loss_info

                loss_anchor = torch.zeros((), device=device)
                if args.lambda_anchor > 0:
                    loss_anchor = l12_anchor_loss(q_syn, p_syn, n_syn, q_h12, p_h12, n_h12, anchor_negatives=args.anchor_negatives)
                    loss = loss + args.lambda_anchor * loss_anchor

                # --- Selection distillation (the v2 core): teach attention WHICH tokens to gather ---
                loss_sel = torch.zeros((), device=device)
                sel_align_doc = torch.zeros((), device=device)
                if args.lambda_selection > 0:
                    t_doc = selection_target(q_h, p_h, q_mask, p_mask, args.sel_temperature)
                    loss_sel = selection_distill_loss(p_attn, t_doc, p_mask)
                    sel_align_doc = selection_overlap(p_attn, t_doc, p_mask)
                    if args.query_selection:
                        t_q = selection_target(p_h, q_h, p_mask, q_mask, args.sel_temperature)
                        loss_sel = loss_sel + selection_distill_loss(q_attn, t_q, q_mask)
                    loss = loss + args.lambda_selection * loss_sel

                # Optional MaxSim SCORE distillation (off by default: redundant with InfoNCE,
                # and a single-vector dot product cannot match full MaxSim ranking).
                loss_maxsim = torch.zeros((), device=device)
                if args.lambda_maxsim_score > 0:
                    with torch.no_grad():
                        teacher_pos = maxsim_pair_scores(q_h, p_h, q_mask, p_mask)
                        teacher_neg = maxsim_pair_scores(q_h, n_h, q_mask, n_mask)
                    s_logits = torch.stack([torch.sum(q_syn * p_syn, -1), torch.sum(q_syn * n_syn, -1)], -1)
                    t_logits = torch.stack([teacher_pos, teacher_neg], -1)
                    t_probs = F.softmax((t_logits / args.teacher_temperature).float(), -1)
                    s_logp = F.log_softmax((s_logits / args.student_temperature).float(), -1)
                    loss_maxsim = F.kl_div(s_logp, t_probs, reduction="batchmean")
                    loss = loss + args.lambda_maxsim_score * loss_maxsim

                loss = loss / args.grad_accum_steps

            scaler.scale(loss).backward()

            # ---- Detection (cheap, batch-level, no extra data) ----
            with torch.no_grad():
                ent_doc = attention_entropy(p_attn, p_mask)
                cos_uni_doc = model.doc_pooler.cos_to_uniform_mean(p_h, p_mask).mean()
                t_pos = maxsim_pair_scores(q_h, p_h, q_mask, p_mask)
                t_neg = maxsim_pair_scores(q_h, n_h, q_mask, n_mask)
                teacher_margin = (t_pos - t_neg).mean()

            for key, value in {
                "loss": loss.detach().float().item() * args.grad_accum_steps,
                "info_nce": loss_info.detach().float().item(),
                "anchor": loss_anchor.detach().float().item(),
                "selection": loss_sel.detach().float().item(),
                "maxsim_score": loss_maxsim.detach().float().item(),
                "acc": acc.detach().float().item(),
                "sel_align_doc": sel_align_doc.detach().float().item(),
                "attn_entropy_doc": ent_doc.detach().float().item(),
                "cos_to_uniform_doc": cos_uni_doc.detach().float().item(),
                "teacher_margin": teacher_margin.detach().float().item(),
            }.items():
                running[key] = running.get(key, 0.0) + value

            if (batch_idx + 1) % args.grad_accum_steps == 0:
                if args.max_grad_norm > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, args.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1

                if global_step % args.log_every == 0:
                    log_metrics = {k: v / args.log_every for k, v in running.items()}
                    running = {}
                    log_metrics.update({"step": global_step, "lr": scheduler.get_last_lr()[0],
                                        "elapsed_sec": round(time.time() - start_time, 2)})
                    LOGGER.info("metrics: %s", json.dumps(log_metrics, ensure_ascii=False))
                    with open(metrics_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(log_metrics, ensure_ascii=False) + "\n")

                if args.save_every > 0 and global_step % args.save_every == 0:
                    save_checkpoint(model, tokenizer, args.output_dir, global_step, args)
                if global_step >= total_steps:
                    break

    save_checkpoint(model, tokenizer, args.output_dir, global_step, args)
    LOGGER.info("[OK] Training finished at step=%d", global_step)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train ESE-IR-SynCLS v2 (selection-distilled single-vector L10).")
    p.add_argument("--model_name_or_path", type=str, default="BAAI/bge-base-en-v1.5")
    p.add_argument("--train_path", type=str, required=True)
    p.add_argument("--data_format", type=str, default="bucket", choices=["auto", "bucket", "triplet"])
    p.add_argument("--output_dir", type=str, required=True)

    p.add_argument("--target_layer", type=int, default=10)
    p.add_argument("--max_length", type=int, default=160)
    p.add_argument("--query_prefix", type=str, default="Represent this sentence for searching relevant passages: ")
    p.add_argument("--doc_prefix", type=str, default="")

    p.add_argument("--pooler_output_size", type=int, default=768)
    p.add_argument("--pooler_attn_hidden_size", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--attn_temperature", type=float, default=1.0)
    p.add_argument("--share_pooler", action="store_true", help="Use ONE pooler for q and d (default: separate).")
    p.add_argument("--post_mlp", action="store_true", help="Add a small residual MLP after pooling (nonlinear aggregator ablation).")

    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--grad_accum_steps", type=int, default=2)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--max_steps", type=int, default=20000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=0.01)
    p.add_argument("--warmup_ratio", type=float, default=0.05)
    p.add_argument("--warmup_steps", type=int, default=-1)
    p.add_argument("--max_grad_norm", type=float, default=1.0)

    p.add_argument("--info_nce_temperature", type=float, default=0.03)
    p.add_argument("--lambda_anchor", type=float, default=0.05)
    p.add_argument("--lambda_selection", type=float, default=0.5, help="Weight of selection distillation (the v2 core).")
    p.add_argument("--sel_temperature", type=float, default=0.1, help="Teacher soft-argmax temp; smaller => sharper selection.")
    p.add_argument("--query_selection", action="store_true", default=True)
    p.add_argument("--no_query_selection", dest="query_selection", action="store_false")
    p.add_argument("--lambda_maxsim_score", type=float, default=0.0, help="Optional MaxSim score distill (off by default).")
    p.add_argument("--teacher_temperature", type=float, default=0.05)
    p.add_argument("--student_temperature", type=float, default=0.05)
    p.add_argument("--anchor_negatives", action="store_true")

    p.add_argument("--hard_prob", type=float, default=1.0)
    p.add_argument("--medium_prob", type=float, default=0.0)
    p.add_argument("--easy_prob", type=float, default=0.0)
    p.add_argument("--max_samples", type=int, default=None)

    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--amp_dtype", type=str, default="bf16", choices=["none", "bf16", "fp16"])
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--trust_remote_code", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--save_every", type=int, default=1000)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
