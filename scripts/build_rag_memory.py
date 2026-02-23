# -*- coding: utf-8 -*-
"""Build RAG memory for LLM-TSAD (optional).

Migrated from: tmp/LLM-TSAD_innov_patch_v1/LLM-TSAD/scripts/build_rag_memory.py

This script iterates over *training* windows (assumed mostly normal) and builds
a lightweight kNN memory used by TimeLLMForecast when:
  --llm_rag_mode knn

The memory file contains:
  - proj: random projection matrix used to compute signatures
  - L: tail length used for signatures
  - keys: normalized signature vectors [M, D]
  - stats: compact stats per window [M, 5] (mean, std, trend, min, max) on normalized inputs
  - meta: dataset name, seq_len, enc_in, etc.

Usage (example):
  python scripts/build_rag_memory.py --data SWaT --window_size 15 --n_pred 3 \
      --is_mas True --llm_use_mas False --llm_rag_dim 128 --out expe/rag_swat.pt

Then at training/testing:
  --llm_rag_mode knn --llm_rag_memory expe/rag_swat.pt --llm_rag_topk 3

Notes
-----
- This script reuses the main training parser (run.py) to keep dataset resolution
  consistent with the main pipeline.
- Run on CPU by default.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Tuple

import torch
import torch.nn.functional as F

# Ensure repo root is on sys.path when running as a script:
#   python scripts/build_rag_memory.py ...
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _normalize_over_time(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Match model.Normalize: normalize over time dimension for each channel."""
    mean = x.mean(dim=1, keepdim=True)
    var = torch.var(x, dim=1, keepdim=True, unbiased=False)
    std = torch.sqrt(var + eps)
    return (x - mean) / std


def _build_signature_and_stats(x_norm: torch.Tensor, proj: torch.Tensor, L: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute retrieval signature and compact stats.

    Args:
        x_norm: [B, T, C] normalized
        proj:   [L*C, D]  random projection
        L:      tail length

    Returns:
        sig:   [B, D] normalized
        stats: [B, 5] (mean, std, trend, min, max)
    """

    B, T, C = x_norm.shape
    L = min(int(L), T)

    tail = x_norm[:, -L:, :].reshape(B, L * C)
    sig = tail @ proj  # [B, D]
    sig = F.normalize(sig, dim=-1)

    mean_all = x_norm.mean(dim=(1, 2))
    std_all = x_norm.std(dim=(1, 2), unbiased=False)
    mean_series = x_norm.mean(dim=2)  # [B, T]
    trend = mean_series.diff(dim=1).sum(dim=1)
    min_all = x_norm.amin(dim=(1, 2))
    max_all = x_norm.amax(dim=(1, 2))
    stats = torch.stack([mean_all, std_all, trend, min_all, max_all], dim=-1)
    return sig, stats


def build_parser() -> argparse.ArgumentParser:
    # Reuse the main training parser so dataset resolution is consistent
    from run import build_arg_parser as _build_train_parser

    parser = _build_train_parser()

    # script-specific args
    parser.add_argument("--out", type=str, default="expe/rag_memory.pt", help="output .pt path")
    parser.add_argument("--max_windows", type=int, default=20000, help="cap number of windows written")
    parser.add_argument("--llm_rag_dim", type=int, default=128, help="signature dimension D")
    parser.add_argument("--llm_rag_tail_len", type=int, default=32, help="tail length L for signature")
    parser.add_argument("--llm_rag_seed", type=int, default=42, help="seed for random projection")

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    device = torch.device("cpu")

    # load train loader
    from run import load_dataloaders

    train_bundle = load_dataloaders(args, device=device)
    # run.load_dataloaders may return (train_loader, val_loader, test_loader, y_test_labels, scaler)
    # but older variants may return fewer. We only need train_loader here.
    if isinstance(train_bundle, (list, tuple)):
        train_loader = train_bundle[0]
    else:
        train_loader = train_bundle

    context_len = int(args.window_size - args.n_pred)
    if context_len <= 0:
        raise ValueError("window_size must be > n_pred for context window.")

    # RAG hyper-params
    L = min(int(getattr(args, "llm_rag_tail_len", 32)), context_len)
    D = int(getattr(args, "llm_rag_dim", 128))
    seed = int(getattr(args, "llm_rag_seed", 42))

    proj = None
    proj_total_dim = None

    keys_list = []
    stats_list = []
    total = 0

    for batch_m in train_loader:
        if bool(getattr(args, "is_mas", False)):
            batch, mas = batch_m
            mas = mas[:, :context_len, ...]
        else:
            batch, mas = batch_m[0], None

        x = batch[:, :context_len, ...]  # [B, T, N, C]
        B, T, N, C = x.shape
        x_flat = x.reshape(B, T, N * C)

        mas_channels = 0
        if bool(getattr(args, "is_mas", False)) and bool(getattr(args, "llm_use_mas", False)):
            if mas is None:
                raise ValueError("is_mas=True and llm_use_mas=True but mas is None.")
            mas_channels = int(mas.shape[-1])  # usually 4
            mas_flat = mas.reshape(B, T, N * mas_channels)
            x_in = torch.cat([x_flat, mas_flat], dim=-1)
        else:
            x_in = x_flat

        # Lazily build projection once we know the true input dim.
        total_dim = int(x_in.shape[-1])
        if proj is None:
            g = torch.Generator()
            g.manual_seed(seed)
            proj = torch.randn((L * total_dim, D), generator=g) / math.sqrt(L * total_dim)
            proj_total_dim = total_dim
        else:
            if proj_total_dim is None or proj_total_dim != total_dim:
                raise ValueError(
                    f"Inconsistent total_dim across batches: first={proj_total_dim}, now={total_dim}. "
                    f"Check dataloader shapes/args (nnodes/out_channels)."
                )

        x_norm = _normalize_over_time(x_in)
        sig, st = _build_signature_and_stats(x_norm, proj, L)
        keys_list.append(sig.cpu())
        stats_list.append(st.cpu())
        total += int(sig.shape[0])

        if total >= int(args.max_windows):
            break

    if not keys_list:
        raise RuntimeError("No windows were collected from train_loader. Check dataset path / loader config.")

    keys = torch.cat(keys_list, dim=0)[: int(args.max_windows)]
    stats = torch.cat(stats_list, dim=0)[: int(args.max_windows)]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    payload = {
        "proj": proj.cpu() if proj is not None else None,
        "L": int(L),
        "keys": keys,
        "stats": stats,
        "meta": {
            "data": str(args.data),
            "seq_len": int(context_len),
            "enc_in": int(proj_total_dim or keys.shape[-1]),
            "rag_dim": int(D),
            "seed": int(seed),
            "is_mas": bool(getattr(args, "is_mas", False)),
            "llm_use_mas": bool(getattr(args, "llm_use_mas", False)),
        },
    }
    torch.save(payload, args.out)
    print(f"[OK] Saved RAG memory: {args.out}  (windows={keys.shape[0]}, dim={keys.shape[1]})")


if __name__ == "__main__":
    main()
