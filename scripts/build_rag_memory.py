# -*- coding: utf-8 -*-
"""Build RAG memory for LLM-TSAD.

This script iterates over *training* windows (assumed mostly normal) and builds
an offline kNN memory used by `model/llm_time_llm.py` when:
  --llm_rag_mode knn|soft

The memory file contains:
  - proj: random projection matrix used to compute retrieval signatures
  - L:    tail length used for signatures
  - keys: normalized signature vectors [M, D]
  - stats: compact per-window stats [M, S] on normalized inputs
  - stat_mu/stat_sigma: dataset-level mean/std of `stats` (for gating & bucketing)
  - (optional) var_embed: variable-id embedding table for topm key
  - meta: config snapshot (data, seq_len, enc_in, key_type, ...)

Key innovations supported (for ablation):
  - `--llm_rag_key_type topm`: Top-M variable-aware retrieval key (less homogeneous
    than flatten-all RP keys for high-dimensional TSAD).
  - `--llm_rag_stats_mode tsad`: extra stats dims (zmax/diff) enabling TSAD-aware
    gating and prompt-friendly bucketing.

Usage examples
--------------
# 1) Baseline RP key memory
python scripts/build_rag_memory.py \
  --data SWaT --window_size 15 --n_pred 3 --is_mas True --llm_use_mas False \
  --llm_rag_dim 128 --llm_rag_tail_len 32 --llm_rag_key_type rp \
  --llm_rag_stats_mode tsad \
  --out expe/rag_swat_rp.pt

# 2) Top-M key memory
python scripts/build_rag_memory.py \
  --data SWaT --window_size 15 --n_pred 3 --is_mas True --llm_use_mas False \
  --llm_rag_dim 128 --llm_rag_tail_len 32 --llm_rag_key_type topm \
  --llm_rag_topm 8 --llm_rag_topm_score diff --llm_rag_var_embed_dim 8 \
  --llm_rag_stats_mode tsad \
  --out expe/rag_swat_topm.pt

Then at training/testing:
  --llm_rag_mode knn|soft --llm_rag_memory <path> --llm_rag_topk 3

Notes
-----
- Runs fully offline on CPU by default.
- Reuses the main training parser (run.py) so dataset resolution is consistent.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

# Ensure repo root is on sys.path when running as a script:
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)


def _normalize_over_time(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """Match model.Normalize: normalize over time dimension for each channel."""
    mean = x.mean(dim=1, keepdim=True)
    var = torch.var(x, dim=1, keepdim=True, unbiased=False)
    std = torch.sqrt(var + eps)
    return (x - mean) / std


def _compute_stats(x_norm: torch.Tensor, stats_mode: str = "tsad") -> torch.Tensor:
    """Compute compact stats on normalized inputs.

    Args:
        x_norm: [B, T, C] normalized.
        stats_mode: 'basic' -> [B,5] (mean,std,trend,min,max)
                    'tsad'  -> [B,8] adds (zmax,diff_mean,diff_max)

    Returns:
        stats: [B, S]
    """

    mean_all = x_norm.mean(dim=(1, 2))
    std_all = x_norm.std(dim=(1, 2), unbiased=False)

    mean_series = x_norm.mean(dim=2)  # [B, T]
    if mean_series.shape[1] > 1:
        trend = mean_series.diff(dim=1).sum(dim=1)
    else:
        trend = torch.zeros_like(mean_all)

    min_all = x_norm.amin(dim=(1, 2))
    max_all = x_norm.amax(dim=(1, 2))

    if stats_mode.lower() == "basic":
        return torch.stack([mean_all, std_all, trend, min_all, max_all], dim=-1)

    # TSAD-friendly extras
    zmax_all = x_norm.abs().amax(dim=(1, 2))
    if x_norm.shape[1] > 1:
        d = x_norm.diff(dim=1).abs()
        diff_mean = d.mean(dim=(1, 2))
        diff_max = d.amax(dim=(1, 2))
    else:
        diff_mean = torch.zeros_like(mean_all)
        diff_max = torch.zeros_like(mean_all)

    return torch.stack([mean_all, std_all, trend, min_all, max_all, zmax_all, diff_mean, diff_max], dim=-1)


def _build_rp_signature(x_norm: torch.Tensor, proj: torch.Tensor, L: int) -> torch.Tensor:
    """Flatten tail and project."""
    B, T, C = x_norm.shape
    L = min(int(L), T)
    tail = x_norm[:, -L:, :].reshape(B, L * C)
    sig = tail @ proj
    return F.normalize(sig, dim=-1)


def _topm_indices(x_norm: torch.Tensor, topm: int, score_mode: str) -> torch.Tensor:
    """Select per-window Top-M variable indices based on a simple TSAD score."""
    B, T, C = x_norm.shape
    M = int(min(max(1, topm), C))
    score_mode = score_mode.lower()

    if score_mode == "diff":
        if T > 1:
            score = x_norm.diff(dim=1).abs().mean(dim=1)  # [B, C]
        else:
            score = x_norm.abs().mean(dim=1)
    elif score_mode == "zmax":
        score = x_norm.abs().amax(dim=1)
    elif score_mode == "var":
        score = x_norm.var(dim=1, unbiased=False)
    else:
        raise ValueError(f"Unknown llm_rag_topm_score: {score_mode}")

    return torch.topk(score, k=M, dim=1).indices  # [B, M]


def _build_topm_signature(
    x_norm: torch.Tensor,
    proj: torch.Tensor,
    L: int,
    topm: int,
    score_mode: str,
    var_embed: Optional[torch.Tensor],
    include_indices: bool,
) -> torch.Tensor:
    """Top-M variable-aware signature: gather tail over selected vars (+ optional var-id embedding)."""

    B, T, C = x_norm.shape
    L = min(int(L), T)
    idx = _topm_indices(x_norm, topm=topm, score_mode=score_mode)  # [B, M]
    M = int(idx.shape[1])

    tail = x_norm[:, -L:, :]  # [B, L, C]
    idx_expand = idx.unsqueeze(1).expand(B, L, M)
    tail_sel = torch.gather(tail, dim=2, index=idx_expand)  # [B, L, M]
    flat = tail_sel.reshape(B, L * M)

    parts = [flat]
    if include_indices and (var_embed is not None):
        ve = var_embed.to(x_norm.device)
        # ve: [C, E]
        emb_sel = ve[idx]  # [B, M, E]
        emb = emb_sel.mean(dim=1)
        parts.append(emb)

    vec = torch.cat(parts, dim=-1)
    if proj.shape[0] != vec.shape[-1]:
        raise ValueError(f"Projection in-dim mismatch: proj_in={proj.shape[0]} vs vec={vec.shape[-1]}")

    sig = vec @ proj
    return F.normalize(sig, dim=-1)


def build_parser() -> argparse.ArgumentParser:
    # Reuse the main training parser so dataset resolution is consistent
    from run import build_arg_parser as _build_train_parser

    parser = _build_train_parser()

    # script-specific args
    parser.add_argument("--out", type=str, default="expe/rag_memory.pt", help="output .pt path")
    parser.add_argument("--max_windows", type=int, default=20000, help="cap number of windows written")

    # RAG key/stats knobs
    parser.add_argument("--llm_rag_dim", type=int, default=128, help="signature dimension D")
    parser.add_argument("--llm_rag_tail_len", type=int, default=32, help="tail length L for signature")
    parser.add_argument("--llm_rag_seed", type=int, default=42, help="seed for random projection / var-id embeddings")
    parser.add_argument("--llm_rag_key_type", type=str, default="rp", choices=["rp", "topm"], help="retrieval key type")

    parser.add_argument("--llm_rag_topm", type=int, default=8, help="(topm key) number of variables to keep")
    parser.add_argument("--llm_rag_topm_score", type=str, default="diff", choices=["diff", "zmax", "var"])
    parser.add_argument("--llm_rag_var_embed_dim", type=int, default=8, help="(topm key) variable-id embedding dim")
    parser.add_argument("--llm_rag_topm_include_indices", default=True, type=eval)

    parser.add_argument(
        "--llm_rag_stats_mode",
        type=str,
        default="tsad",
        choices=["basic", "tsad"],
        help="stats dims stored in memory (basic=5, tsad=8)",
    )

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
    key_type = str(getattr(args, "llm_rag_key_type", "rp")).lower()
    stats_mode = str(getattr(args, "llm_rag_stats_mode", "tsad")).lower()

    proj: Optional[torch.Tensor] = None
    proj_in_dim: Optional[int] = None
    total_dim_ref: Optional[int] = None
    var_embed: Optional[torch.Tensor] = None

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

        if bool(getattr(args, "is_mas", False)) and bool(getattr(args, "llm_use_mas", False)):
            if mas is None:
                raise ValueError("is_mas=True and llm_use_mas=True but mas is None.")
            mas_channels = int(mas.shape[-1])
            mas_flat = mas.reshape(B, T, N * mas_channels)
            x_in = torch.cat([x_flat, mas_flat], dim=-1)
        else:
            x_in = x_flat

        total_dim = int(x_in.shape[-1])
        if total_dim_ref is None:
            total_dim_ref = total_dim
        elif total_dim_ref != total_dim:
            raise ValueError(
                f"Inconsistent total_dim across batches: first={total_dim_ref}, now={total_dim}. "
                f"Check dataloader shapes/args (nnodes/out_channels)."
            )

        # Lazily build proj (and var_embed) once we know true enc_in.
        if proj is None:
            g = torch.Generator()
            g.manual_seed(seed)

            if key_type == "topm":
                topm = int(getattr(args, "llm_rag_topm", 8))
                M_use = int(min(max(1, topm), total_dim))
                include_idx = bool(getattr(args, "llm_rag_topm_include_indices", True))
                E = int(getattr(args, "llm_rag_var_embed_dim", 8)) if include_idx else 0

                proj_in_dim = int(L * M_use + E)
                proj = torch.randn((proj_in_dim, D), generator=g) / math.sqrt(max(1, proj_in_dim))

                if include_idx and E > 0:
                    ve = torch.randn((total_dim, E), generator=g)
                    var_embed = F.normalize(ve, dim=-1)
                else:
                    var_embed = None
            else:
                proj_in_dim = int(L * total_dim)
                proj = torch.randn((proj_in_dim, D), generator=g) / math.sqrt(max(1, proj_in_dim))
                var_embed = None

        x_norm = _normalize_over_time(x_in)

        if key_type == "topm":
            sig = _build_topm_signature(
                x_norm,
                proj=proj,
                L=L,
                topm=int(getattr(args, "llm_rag_topm", 8)),
                score_mode=str(getattr(args, "llm_rag_topm_score", "diff")),
                var_embed=var_embed,
                include_indices=bool(getattr(args, "llm_rag_topm_include_indices", True)),
            )
        else:
            sig = _build_rp_signature(x_norm, proj=proj, L=L)

        st = _compute_stats(x_norm, stats_mode=stats_mode)

        keys_list.append(sig.cpu())
        stats_list.append(st.cpu())
        total += int(sig.shape[0])

        if total >= int(args.max_windows):
            break

    if not keys_list:
        raise RuntimeError("No windows were collected from train_loader. Check dataset path / loader config.")

    keys = torch.cat(keys_list, dim=0)[: int(args.max_windows)]
    stats = torch.cat(stats_list, dim=0)[: int(args.max_windows)]

    stat_mu = stats.mean(dim=0)
    stat_sigma = stats.std(dim=0, unbiased=False).clamp_min(1e-6)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    meta = {
        "data": str(args.data),
        "seq_len": int(context_len),
        "enc_in": int(total_dim_ref or 0),
        "rag_dim": int(D),
        "seed": int(seed),
        "is_mas": bool(getattr(args, "is_mas", False)),
        "llm_use_mas": bool(getattr(args, "llm_use_mas", False)),
        "key_type": str(key_type),
        "stats_mode": str(stats_mode),
    }

    if key_type == "topm":
        meta.update(
            {
                "topm": int(getattr(args, "llm_rag_topm", 8)),
                "topm_score": str(getattr(args, "llm_rag_topm_score", "diff")),
                "var_embed_dim": int(getattr(args, "llm_rag_var_embed_dim", 8)),
                "topm_include_indices": bool(getattr(args, "llm_rag_topm_include_indices", True)),
            }
        )

    payload = {
        "proj": proj.cpu() if proj is not None else None,
        "L": int(L),
        "keys": keys,
        "stats": stats,
        "stat_mu": stat_mu,
        "stat_sigma": stat_sigma,
        "key_type": str(key_type),
        "meta": meta,
    }

    if var_embed is not None:
        payload["var_embed"] = var_embed.cpu()

    torch.save(payload, args.out)
    print(
        f"[OK] Saved RAG memory: {args.out}  "
        f"(windows={keys.shape[0]}, dim={keys.shape[1]}, key_type={key_type}, stats_mode={stats_mode})"
    )


if __name__ == "__main__":
    main()
