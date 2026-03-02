"""TimeLLM-style core for multivariate time-series forecasting (used for TSAD).

This module implements the core idea from:
  TIME-LLM: Time Series Forecasting by Reprogramming Large Language Models

Adaptation goals for this repository (LLM-TSAD):
  - Provide a lightweight, self-contained implementation that can be plugged into
    the STAMP training/evaluation pipeline.
  - Keep the LLM frozen; train only small reprogramming + heads.
  - Support multivariate inputs (many sensors/features).
  - Provide prompt ablations (none / dataset / stats / stats_short).

Upgrades integrated from tmp/LLM-TSAD_innov_patch_v1:
  - Cross-variable patch tokens (optional): represent each time patch as a *multivariate*
    token (all sensors together) so the frozen LLM can model cross-sensor coupling.
    Controlled by cfg.patch_mode: 'channel' | 'multivar'.
  - Prompt length is capped so that (prompt + patch tokens) fits into LLM context.
  - Optional Retrieval-augmented Prompt-as-Prefix (RAG-PaP): retrieve similar normal
    windows (precomputed) and inject a short reference line into the prompt.

NOTE
----
We keep the public API stable:
  - TimeLLMTSADConfig
  - TimeLLMForecast

The rest of STAMP integration happens in model/llm_wrappers.py.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------- small utilities --------------------------


def _safe_read_text(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def _infer_prompt_path(dataset_name: str, prompt_root: str) -> str:
    """Return best-effort prompt file path."""
    # allow both "SWaT" and "SWAT" casing
    cand = [
        os.path.join(prompt_root, f"{dataset_name}.txt"),
        os.path.join(prompt_root, f"{dataset_name.lower()}.txt"),
        os.path.join(prompt_root, f"{dataset_name.upper()}.txt"),
    ]
    for p in cand:
        if os.path.exists(p):
            return p
    # fallback
    generic = os.path.join(prompt_root, "generic.txt")
    if os.path.exists(generic):
        return generic
    return cand[0]


def _debug_enabled() -> bool:
    return str(os.environ.get("LLM_TSAD_DEBUG_PROMPT", "0")).strip().lower() in {"1", "true", "yes", "y"}


def _get_llm_max_positions(model: nn.Module) -> int:
    """Best-effort: return model's max context length."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 2048
    for k in ("n_positions", "max_position_embeddings", "seq_length", "max_seq_len"):
        v = getattr(cfg, k, None)
        if isinstance(v, int) and v > 0:
            return int(v)
    return 2048


# -------------------------- normalization (RevIN-like) --------------------------


class Normalize(nn.Module):
    """Standardization over time dimension.

    Stores per-sample mean/std so that outputs can be denormalized.
    """

    def __init__(self, num_features: int, eps: float = 1e-5, affine: bool = False):
        super().__init__()
        self.num_features = int(num_features)
        self.eps = float(eps)
        self.affine = bool(affine)
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

        self._mean: Optional[torch.Tensor] = None
        self._stdev: Optional[torch.Tensor] = None

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        if mode not in {"norm", "denorm"}:
            raise ValueError(f"Normalize mode must be 'norm' or 'denorm', got: {mode}")
        if mode == "norm":
            mean = x.mean(dim=1, keepdim=True).detach()
            var = torch.var(x, dim=1, keepdim=True, unbiased=False)
            stdev = torch.sqrt(var + self.eps).detach()
            self._mean = mean
            self._stdev = stdev
            x = (x - mean) / stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x

        if self._mean is None or self._stdev is None:
            raise RuntimeError("Normalize.denorm called before norm")
        if self.affine:
            x = (x - self.affine_bias) / (self.affine_weight + self.eps)
        return x * self._stdev + self._mean


# -------------------------- patch embedding --------------------------


class TokenEmbedding(nn.Module):
    """Conv1d token embedding for a patch (channel-independent mode)."""

    def __init__(self, c_in: int, d_model: int):
        super().__init__()
        padding = 1 if torch.__version__ >= "1.5.0" else 2
        self.tokenConv = nn.Conv1d(
            in_channels=c_in,
            out_channels=d_model,
            kernel_size=3,
            padding=padding,
            padding_mode="circular",
            bias=False,
        )
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="leaky_relu")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, patch_nums, patch_len]
        x = self.tokenConv(x.permute(0, 2, 1)).transpose(1, 2)
        return x


class ReplicationPad1d(nn.Module):
    def __init__(self, padding: Tuple[int, int]):
        super().__init__()
        self.padding = padding

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, T]
        return F.pad(x, self.padding, mode="replicate")


class PatchEmbedding(nn.Module):
    """Patchify each variable along time and embed patches (channel-independent)."""

    def __init__(self, d_model: int, patch_len: int, stride: int, dropout: float):
        super().__init__()
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.padding_patch_layer = ReplicationPad1d((0, self.stride))
        self.value_embedding = TokenEmbedding(self.patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Args:
        x: [B, N, T]
        Returns:
          enc_out: [(B*N), patch_nums, d_model]
          n_vars: N
        """
        n_vars = x.shape[1]
        x = self.padding_patch_layer(x)
        x = x.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, N, patch_nums, patch_len]
        x = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))
        x = self.value_embedding(x)
        return self.dropout(x), n_vars


class CrossVariablePatchEmbedding(nn.Module):
    """Cross-variable patch tokens.

    Input:  x [B, T, C]
    Output: enc_out [B, patch_nums, d_model]
    """

    def __init__(self, enc_in: int, d_model: int, patch_len: int, stride: int, dropout: float):
        super().__init__()
        self.enc_in = int(enc_in)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.padding_patch_layer = ReplicationPad1d((0, self.stride))
        self.proj = nn.Linear(self.enc_in * self.patch_len, d_model)
        self.dropout = nn.Dropout(dropout)

        nn.init.xavier_uniform_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"CrossVariablePatchEmbedding expects [B,T,C], got {tuple(x.shape)}")
        B, T, C = x.shape
        if C != self.enc_in:
            raise ValueError(f"enc_in mismatch: module enc_in={self.enc_in}, got C={C}")

        x_ct = x.permute(0, 2, 1).contiguous()  # [B, C, T]
        x_ct = self.padding_patch_layer(x_ct)   # [B, C, T+stride]
        x_patch = x_ct.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, C, patch_nums, patch_len]
        x_patch = x_patch.permute(0, 2, 1, 3).contiguous()  # [B, patch_nums, C, patch_len]
        x_flat = x_patch.reshape(B, x_patch.shape[1], C * self.patch_len)  # [B, patch_nums, C*patch_len]
        enc = self.proj(x_flat)
        return self.dropout(enc)


class CrossVariablePatchEmbeddingV2(nn.Module):
    """Cross-variable patch tokens (v2).

    Motivation
    ----------
    The v1 multivar mode flattens (C * patch_len) and projects directly to d_model.
    This is compact but can be too lossy when C is large.

    v2 keeps a per-channel patch embedding first, then performs a lightweight
    cross-channel attention **within each time patch**, and finally pools to one
    token per patch.

    Input:  x [B, T, C]
    Output: enc_out [B, patch_nums, d_model]
    """

    def __init__(self, enc_in: int, d_model: int, patch_len: int, stride: int, n_heads: int, dropout: float):
        super().__init__()
        self.enc_in = int(enc_in)
        self.patch_len = int(patch_len)
        self.stride = int(stride)
        self.padding_patch_layer = ReplicationPad1d((0, self.stride))

        self.patch_proj = nn.Linear(self.patch_len, d_model)
        self.patch_norm = nn.LayerNorm(d_model)

        nh = int(n_heads)
        nh = max(1, min(nh, int(d_model)))
        if int(d_model) % nh != 0:
            for cand in range(nh, 0, -1):
                if int(d_model) % cand == 0:
                    nh = cand
                    break
        self.chan_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nh, dropout=float(dropout), batch_first=True)
        self.dropout = nn.Dropout(float(dropout))

        nn.init.xavier_uniform_(self.patch_proj.weight)
        if self.patch_proj.bias is not None:
            nn.init.zeros_(self.patch_proj.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"CrossVariablePatchEmbeddingV2 expects [B,T,C], got {tuple(x.shape)}")
        B, T, C = x.shape
        if C != self.enc_in:
            raise ValueError(f"enc_in mismatch: module enc_in={self.enc_in}, got C={C}")

        x_ct = x.permute(0, 2, 1).contiguous()  # [B, C, T]
        x_ct = self.padding_patch_layer(x_ct)
        x_patch = x_ct.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # [B, C, P, L]
        x_patch = x_patch.permute(0, 2, 1, 3).contiguous()  # [B, P, C, L]
        B, P, C, _L = x_patch.shape

        h = self.patch_proj(x_patch)  # [B,P,C,d_model]
        h = self.patch_norm(h)
        h = self.dropout(h)

        h2 = h.view(B * P, C, -1)
        attn_out, _ = self.chan_attn(h2, h2, h2, need_weights=False)
        pooled = attn_out.mean(dim=1).view(B, P, -1)
        return self.dropout(pooled)


# -------------------------- reprogramming layer --------------------------


class ReprogrammingLayer(nn.Module):
    """Align time-series token space to LLM embedding space via cross-attention.

    v2 additions:
      - sparse prototype routing (top-k over text prototypes)
      - temperature scaling & prototype dropout
      - explainable regularizers (entropy / usage / diversity)
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_keys: Optional[int] = None,
        d_llm: Optional[int] = None,
        attn_dropout: float = 0.1,
        *,
        proto_topk: int = 0,
        proto_temp: float = 1.0,
        proto_dropout: float = 0.0,
        proto_entropy_weight: float = 0.0,
        proto_usage_weight: float = 0.0,
        proto_diversity_weight: float = 0.0,
    ):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_llm = d_llm or d_model
        self.n_heads = int(n_heads)
        self.d_keys = int(d_keys)
        self.d_llm = int(d_llm)

        # --- v2: sparse prototype routing & regularization ---
        self.proto_topk = int(proto_topk)
        self.proto_temp = float(proto_temp)
        self.proto_dropout = float(proto_dropout)
        self.proto_entropy_weight = float(proto_entropy_weight)
        self.proto_usage_weight = float(proto_usage_weight)
        self.proto_diversity_weight = float(proto_diversity_weight)

        # cached for debugging / aux loss
        self.last_attn: Optional[torch.Tensor] = None
        self.last_aux_loss: Optional[torch.Tensor] = None

        self.query_projection = nn.Linear(d_model, self.d_keys * self.n_heads)
        self.key_projection = nn.Linear(self.d_llm, self.d_keys * self.n_heads)
        self.value_projection = nn.Linear(self.d_llm, self.d_keys * self.n_heads)
        self.out_projection = nn.Linear(self.d_keys * self.n_heads, self.d_llm)
        self.dropout = nn.Dropout(attn_dropout)

    def forward(self, target_embedding: torch.Tensor, source_embedding: torch.Tensor) -> torch.Tensor:
        """Args:
        target_embedding: [B, L, d_model]
        source_embedding: [S, d_llm]
        Returns:
        out: [B, L, d_llm]
        """
        B, L, _ = target_embedding.shape
        S, _ = source_embedding.shape
        H = self.n_heads

        q = self.query_projection(target_embedding).view(B, L, H, -1)
        k = self.key_projection(source_embedding).view(S, H, -1)
        v = self.value_projection(source_embedding).view(S, H, -1)

        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.einsum("blhd,shd->bhls", q, k) * scale

        # temperature (lower -> sharper)
        temp = max(1e-4, float(self.proto_temp))
        scores = scores / temp

        # prototype dropout (drop whole prototypes before softmax)
        if self.proto_dropout > 0.0 and self.training:
            # same mask across batch & time to avoid noisy routing
            drop_mask = torch.rand((1, H, 1, S), device=scores.device) < float(self.proto_dropout)
            scores = scores.masked_fill(drop_mask, -1e9)

        # top-k sparse routing
        if self.proto_topk and int(self.proto_topk) > 0 and int(self.proto_topk) < S:
            k_top = int(self.proto_topk)
            topv, topi = torch.topk(scores, k=k_top, dim=-1, largest=True)
            masked = torch.full_like(scores, -1e9)
            masked.scatter_(-1, topi, topv)
            scores = masked

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        # cache attention for debugging & aux regularization
        self.last_attn = attn

        # --- v2: aux regularization losses ---
        aux = None
        if (self.proto_entropy_weight > 0.0) or (self.proto_usage_weight > 0.0) or (self.proto_diversity_weight > 0.0):
            eps = 1e-8
            aux_terms: list[torch.Tensor] = []

            # (1) entropy penalty: encourage sharp routing (sparse-like)
            if self.proto_entropy_weight > 0.0:
                ent = (-attn * torch.log(attn + eps)).sum(dim=-1)  # [B,H,L]
                ent = ent.mean()
                aux_terms.append(float(self.proto_entropy_weight) * ent)

            # (2) usage regularization: prevent prototype collapse (encourage head-wise uniform usage)
            if self.proto_usage_weight > 0.0:
                usage = attn.mean(dim=(0, 2))  # [H,S]
                usage = usage / (usage.sum(dim=-1, keepdim=True) + eps)
                uniform = torch.full_like(usage, 1.0 / float(S))
                kl = (usage * (torch.log(usage + eps) - torch.log(uniform + eps))).sum(dim=-1).mean()
                aux_terms.append(float(self.proto_usage_weight) * kl)

            # (3) prototype diversity: penalize high cosine similarity among prototypes
            if self.proto_diversity_weight > 0.0:
                # source_embedding: [S, d_llm]
                p = F.normalize(source_embedding, dim=-1)
                gram = p @ p.t()  # [S,S]
                off = gram - torch.eye(S, device=gram.device, dtype=gram.dtype)
                div = (off ** 2).mean()
                aux_terms.append(float(self.proto_diversity_weight) * div)

            aux = torch.stack(aux_terms).sum() if aux_terms else None

        self.last_aux_loss = aux

        out = torch.einsum("bhls,shd->blhd", attn, v)
        out = out.reshape(B, L, -1)
        return self.out_projection(out)


# -------------------------- output heads --------------------------


class FlattenHead(nn.Module):
    """Per-variable head (channel-independent mode)."""

    def __init__(self, nf: int, target_window: int, head_dropout: float = 0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, d_ff, patch_nums]
        x = self.flatten(x)  # [B, C, nf]
        if x.dtype != self.linear.weight.dtype:
            x = x.to(dtype=self.linear.weight.dtype)
        x = self.linear(x)
        return self.dropout(x)


class MultivarFlattenHead(nn.Module):
    """Cross-variable head (multivar patch mode).

    Input:  ts_out [B, d_ff, patch_nums]
    Output: y_hat  [B, pred_len, C]
    """

    def __init__(self, nf: int, pred_len: int, enc_in: int, head_dropout: float = 0.0):
        super().__init__()
        self.nf = int(nf)
        self.pred_len = int(pred_len)
        self.enc_in = int(enc_in)
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.nf, self.pred_len * self.enc_in)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.flatten(x)
        if z.dtype != self.linear.weight.dtype:
            z = z.to(dtype=self.linear.weight.dtype)
        z = self.linear(z)
        z = self.dropout(z)
        return z.view(z.shape[0], self.pred_len, self.enc_in)


class GaussianFlattenHead(nn.Module):
    """Per-variable Gaussian head (channel-independent mode).

    Returns:
      mu      : [B, C, target_window]
      log_var : [B, C, target_window]
    """

    def __init__(self, nf: int, target_window: int, head_dropout: float = 0.0):
        super().__init__()
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(nf, target_window * 2)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.flatten(x)  # [B, C, nf]
        if z.dtype != self.linear.weight.dtype:
            z = z.to(dtype=self.linear.weight.dtype)
        z = self.linear(z)
        z = self.dropout(z)
        mu, log_var = torch.chunk(z, chunks=2, dim=-1)
        return mu, log_var


class GaussianMultivarFlattenHead(nn.Module):
    """Cross-variable Gaussian head (multivar patch mode).

    Input:  ts_out [B, d_ff, patch_nums]
    Output: mu/log_var  [B, pred_len, C]
    """

    def __init__(self, nf: int, pred_len: int, enc_in: int, head_dropout: float = 0.0):
        super().__init__()
        self.nf = int(nf)
        self.pred_len = int(pred_len)
        self.enc_in = int(enc_in)
        self.flatten = nn.Flatten(start_dim=-2)
        self.linear = nn.Linear(self.nf, self.pred_len * self.enc_in * 2)
        self.dropout = nn.Dropout(head_dropout)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.flatten(x)
        if z.dtype != self.linear.weight.dtype:
            z = z.to(dtype=self.linear.weight.dtype)
        z = self.linear(z)
        z = self.dropout(z)
        z = z.view(z.shape[0], self.pred_len, self.enc_in, 2)
        mu = z[..., 0]
        log_var = z[..., 1]
        return mu, log_var


# -------------------------- lag util (optional, used for prompt) --------------------------


def calcute_lags_fft(x: torch.Tensor, top_k: int) -> torch.Tensor:
    if top_k <= 0:
        return torch.zeros((x.shape[0], 0), device=x.device, dtype=torch.long)

    q_fft = torch.fft.rfft(x.permute(0, 2, 1).contiguous(), dim=-1)
    k_fft = torch.fft.rfft(x.permute(0, 2, 1).contiguous(), dim=-1)
    res = q_fft * torch.conj(k_fft)
    corr = torch.fft.irfft(res, dim=-1)
    mean_value = corr.mean(dim=1)
    _, lags = torch.topk(mean_value, top_k, dim=-1)
    return lags


# -------------------------- config --------------------------


@dataclass
class TimeLLMTSADConfig:
    """Config surface consumed by TimeLLMForecast."""

    # data
    seq_len: int
    pred_len: int
    enc_in: int

    # patching
    patch_len: int = 16
    stride: int = 8
    patch_mode: str = "channel"  # channel | multivar | multivar_v2

    # model dims
    d_model: int = 32
    d_ff: int = 32
    n_heads: int = 4
    dropout: float = 0.1

    # ---- v2: reprogramming (prototype routing) ----
    # Sparse prototype routing is enabled when proto_topk > 0.
    proto_topk: int = 0
    proto_temp: float = 1.0
    proto_dropout: float = 0.0
    # Regularizers (all are optional; set to 0 to disable)
    proto_entropy_weight: float = 0.0
    proto_usage_weight: float = 0.0
    proto_diversity_weight: float = 0.0

    # llm
    llm_model: str = "gpt2"
    llm_backend: str = "gpt2"  # gpt2 | bert | llama
    llm_layers: int = 6
    llm_pretrained: bool = True
    llm_grad_ckpt: bool = False
    llm_load_in_4bit: bool = False
    llm_load_in_8bit: bool = False
    llm_dtype: str = "auto"  # auto | float16 | bfloat16 | float32

    # HuggingFace loading controls
    hf_cache_dir: Optional[str] = None
    hf_local_files_only: bool = False

    # Forward controls
    llm_use_cache: bool = False

    # Output representation from frozen LLM hidden states
    use_llm_output_proj: bool = True
    llm_out_proj_dropout: float = 0.0

    # prompt
    prompt_mode: str = "stats_short"  # none | dataset | stats | stats_short | tsad_short | tsad | tsad_hybrid
    prompt_root: str = "expe/prompt_bank"
    dataset_name: str = "SWaT"
    prompt_domain: str = "anomaly_detection"
    top_k_lags: int = 5
    prompt_max_length: int = 512

    # ---- TSAD-PaP++ (diagnostic prompt + conditional soft-prefix) ----
    diag_top_m: int = 3
    diag_prefix_len: int = 0
    diag_prefix_dropout: float = 0.0
    diag_prefix_share: bool = True

    # Diagnostic field toggles
    diag_enable_corr: bool = False
    diag_corr_top_pairs: int = 2
    diag_enable_ms: bool = True
    diag_ms_short_window: int = 3
    diag_ms_long_window: int = 7
    diag_ms_spike_thr: float = 1.5

    # Change-type heuristic thresholds
    diag_jump_z: float = 3.0
    diag_drift_z: float = 1.5
    diag_stuck_ratio: float = 0.8

    # Suspect-variable scoring weights
    diag_w_dev: float = 1.0
    diag_w_change: float = 1.0
    diag_w_trend: float = 0.5
    diag_w_stuck: float = 0.5

    # Raw/multi-scale metadata (filled by wrapper)
    raw_dim: int = 0
    mas_channels: int = 4

    # RAG-PaP (optional)
    rag_mode: str = "none"  # none | knn | soft
    rag_memory_path: str = ""
    rag_topk: int = 3
    rag_max_items: int = 10000
    rag_seed: int = 42
    rag_prefix_len: int = 4
    rag_prefix_dropout: float = 0.0

    # RAG key / retrieval variants (ablation-friendly)
    rag_key_type: str = "rp"  # rp | topm
    rag_topm: int = 8
    rag_topm_score: str = "diff"  # diff | zmax | var
    rag_var_embed_dim: int = 8
    rag_topm_include_indices: bool = True

    # kNN-RAG text formatting (prompt-friendly)
    rag_knn_format: str = "numeric"  # numeric | bucket
    rag_knn_use_gate: bool = False
    rag_knn_sim_th: float = 0.2
    rag_bucket_zth: float = 0.5

    # soft-RAG confidence gating (mitigate precision↑ recall↓)
    rag_gate_mode: str = "none"  # none | margin | top1 | incon | margin_incon | top1_incon
    rag_gate_conf_th: float = 0.0
    rag_gate_conf_tau: float = 0.1
    rag_gate_incon_th: float = 1.0
    rag_gate_incon_tau: float = 0.5
    rag_gate_suspect_th: float = 2.5
    rag_gate_suspect_tau: float = 0.5
    rag_gate_min: float = 0.0
    rag_gate_max: float = 1.0

    # output
    head_dropout: float = 0.0
    pred_activation: str = "none"  # none | sigmoid | tanh

    # ---- v2: output head type ----
    head_type: str = "deterministic"  # deterministic | gaussian
    sigma_min: float = 1e-3
    sigma_max: float = 10.0


# -------------------------- core model --------------------------


class TimeLLMForecast(nn.Module):
    """A Time-LLM style forecaster: x -> y_hat (next pred_len).

    Input:  x [B, seq_len, enc_in]
    Output: y [B, pred_len, enc_in]
    """

    def __init__(self, cfg: TimeLLMTSADConfig):
        super().__init__()
        self.cfg = cfg

        # Always define attributes used in forward to prevent AttributeError
        self.llm_out_proj: Optional[nn.Module] = None

        # Robustness: if user passes incompatible patch_len/seq_len, clamp instead of crashing.
        if cfg.patch_len > cfg.seq_len:
            cfg.patch_len = int(cfg.seq_len)
        if cfg.stride <= 0:
            cfg.stride = 1
        if cfg.stride > cfg.patch_len:
            cfg.stride = int(cfg.patch_len)

        # lazy import transformers (so that non-LLM baselines do not require it)
        from transformers import (
            AutoConfig,
            AutoModel,
            AutoTokenizer,
            BertConfig,
            BertModel,
            BertTokenizer,
            GPT2Config,
            GPT2Model,
        )

        # ---- tokenizer & llm ----
        # We support 3 backends (same spirit as Time-LLM): gpt2 / bert / llama.
        backend = (cfg.llm_backend or "gpt2").lower()
        self.llm_backend = backend

        torch_dtype = None
        if cfg.llm_dtype == "float16":
            torch_dtype = torch.float16
        elif cfg.llm_dtype == "bfloat16":
            torch_dtype = torch.bfloat16
        elif cfg.llm_dtype == "float32":
            torch_dtype = torch.float32

        # bitsandbytes quantization is optional
        quantization_config = None
        if cfg.llm_load_in_4bit or cfg.llm_load_in_8bit:
            try:
                from transformers import BitsAndBytesConfig

                quantization_config = BitsAndBytesConfig(
                    load_in_4bit=bool(cfg.llm_load_in_4bit),
                    load_in_8bit=bool(cfg.llm_load_in_8bit),
                )
            except Exception:
                quantization_config = None

        # common kwargs for HF from_pretrained
        hf_kwargs = {
            "cache_dir": getattr(cfg, "hf_cache_dir", None),
            "local_files_only": bool(getattr(cfg, "hf_local_files_only", False)),
        }

        if backend == "gpt2":
            # NOTE: In some offline/cache_dir layouts, GPT2Tokenizer may resolve vocab_file=None.
            # AutoTokenizer is more robust with HF cache (models--*/snapshots/*) and supports local_files_only.
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.llm_model, use_fast=True, **hf_kwargs)
            if getattr(self.tokenizer, "pad_token", None) is None:
                self.tokenizer.pad_token = getattr(self.tokenizer, "eos_token", None)
            # causal LMs benefit from left padding when we append patch tokens
            try:
                self.tokenizer.padding_side = "left"
            except Exception:
                pass
            if cfg.llm_pretrained:
                self.llm_model = GPT2Model.from_pretrained(
                    cfg.llm_model,
                    output_attentions=False,
                    output_hidden_states=False,
                    torch_dtype=torch_dtype,
                    quantization_config=quantization_config,
                    **hf_kwargs,
                )
            else:
                # random init GPT2 (ablation)
                base_cfg = GPT2Config.from_pretrained(cfg.llm_model, **hf_kwargs)
                self.llm_model = GPT2Model(base_cfg)

            # truncate
            self.llm_model.h = self.llm_model.h[: int(cfg.llm_layers)]
            self.llm_hidden_size = int(self.llm_model.config.n_embd)

        elif backend == "bert":
            self.tokenizer = BertTokenizer.from_pretrained(cfg.llm_model, **hf_kwargs)
            if cfg.llm_pretrained:
                self.llm_model = BertModel.from_pretrained(
                    cfg.llm_model,
                    output_attentions=False,
                    output_hidden_states=False,
                    torch_dtype=torch_dtype,
                    quantization_config=quantization_config,
                    **hf_kwargs,
                )
            else:
                base_cfg = BertConfig.from_pretrained(cfg.llm_model, **hf_kwargs)
                self.llm_model = BertModel(base_cfg)

            self.llm_model.encoder.layer = self.llm_model.encoder.layer[: int(cfg.llm_layers)]
            self.llm_hidden_size = int(self.llm_model.config.hidden_size)

        else:
            self.tokenizer = AutoTokenizer.from_pretrained(cfg.llm_model, use_fast=True, **hf_kwargs)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = getattr(self.tokenizer, "eos_token", None) or self.tokenizer.pad_token
            try:
                if "llama" in backend or "gpt" in backend:
                    self.tokenizer.padding_side = "left"
            except Exception:
                pass

            if cfg.llm_pretrained:
                self.llm_model = AutoModel.from_pretrained(
                    cfg.llm_model,
                    output_attentions=False,
                    output_hidden_states=False,
                    torch_dtype=torch_dtype,
                    quantization_config=quantization_config,
                    **hf_kwargs,
                )
            else:
                base_cfg = AutoConfig.from_pretrained(cfg.llm_model, **hf_kwargs)
                self.llm_model = AutoModel.from_config(base_cfg)

            if hasattr(self.llm_model, "layers"):
                self.llm_model.layers = self.llm_model.layers[: int(cfg.llm_layers)]
            elif hasattr(self.llm_model, "model") and hasattr(self.llm_model.model, "layers"):
                self.llm_model.model.layers = self.llm_model.model.layers[: int(cfg.llm_layers)]

            self.llm_hidden_size = int(getattr(self.llm_model.config, "hidden_size", None) or getattr(self.llm_model.config, "n_embd", 768))

        if cfg.llm_grad_ckpt and hasattr(self.llm_model, "gradient_checkpointing_enable"):
            self.llm_model.gradient_checkpointing_enable()

        # freeze llm
        for p in self.llm_model.parameters():
            p.requires_grad = False

        self.llm_max_positions = _get_llm_max_positions(self.llm_model)

        # prompt bank
        prompt_file = _infer_prompt_path(cfg.dataset_name, cfg.prompt_root)
        self.prompt_file = prompt_file
        self.dataset_description = _safe_read_text(prompt_file)
        if _debug_enabled():
            desc_len = len((self.dataset_description or "").strip())
            print(f"[LLM Prompt] mode={cfg.prompt_mode} root={cfg.prompt_root} file={prompt_file} desc_chars={desc_len}")

        self.normalize_layer = Normalize(cfg.enc_in, affine=False)

        pm = (cfg.patch_mode or "channel").lower()
        if pm not in ("channel", "multivar", "multivar_v2"):
            raise ValueError(f"Unknown patch_mode: {cfg.patch_mode}. Use 'channel', 'multivar', or 'multivar_v2'.")
        self.patch_mode = pm

        if self.patch_mode == "channel":
            self.patch_embedding = PatchEmbedding(cfg.d_model, cfg.patch_len, cfg.stride, cfg.dropout)
        elif self.patch_mode == "multivar":
            self.patch_embedding = CrossVariablePatchEmbedding(cfg.enc_in, cfg.d_model, cfg.patch_len, cfg.stride, cfg.dropout)
        else:
            self.patch_embedding = CrossVariablePatchEmbeddingV2(
                cfg.enc_in,
                cfg.d_model,
                cfg.patch_len,
                cfg.stride,
                n_heads=max(1, int(cfg.n_heads)),
                dropout=float(cfg.dropout),
            )

        # token prototypes
        self.vocab_size = int(getattr(self.llm_model.config, "vocab_size", 50257))
        self.num_tokens = int(min(1000, max(128, cfg.d_ff)))
        self.mapping_layer = nn.Linear(self.vocab_size, self.num_tokens)

        self.reprogramming_layer = ReprogrammingLayer(
            d_model=cfg.d_model,
            n_heads=cfg.n_heads,
            d_keys=cfg.d_model // cfg.n_heads,
            d_llm=self.llm_hidden_size,
            attn_dropout=cfg.dropout,
            proto_topk=int(getattr(cfg, "proto_topk", 0)),
            proto_temp=float(getattr(cfg, "proto_temp", 1.0)),
            proto_dropout=float(getattr(cfg, "proto_dropout", 0.0)),
            proto_entropy_weight=float(getattr(cfg, "proto_entropy_weight", 0.0)),
            proto_usage_weight=float(getattr(cfg, "proto_usage_weight", 0.0)),
            proto_diversity_weight=float(getattr(cfg, "proto_diversity_weight", 0.0)),
        )

        # cache aux loss for trainer (e.g., prototype regs)
        self.last_aux_loss: Optional[torch.Tensor] = None

        patch_nums = int((cfg.seq_len - cfg.patch_len) / cfg.stride + 2)
        self.patch_nums = patch_nums
        head_nf = int(cfg.d_ff) * patch_nums

        # ---- v2: deterministic vs gaussian output head ----
        self.head_type = str(getattr(cfg, "head_type", "deterministic") or "deterministic").lower()
        self.sigma_min = float(getattr(cfg, "sigma_min", 1e-3))
        self.sigma_max = float(getattr(cfg, "sigma_max", 10.0))

        if self.patch_mode == "channel":
            if self.head_type == "gaussian":
                self.output_projection_channel = GaussianFlattenHead(
                    nf=head_nf,
                    target_window=cfg.pred_len,
                    head_dropout=cfg.head_dropout,
                )
            else:
                self.output_projection_channel = FlattenHead(
                    nf=head_nf,
                    target_window=cfg.pred_len,
                    head_dropout=cfg.head_dropout,
                )
            self.output_projection_multivar = None
        else:
            self.output_projection_channel = None
            if self.head_type == "gaussian":
                self.output_projection_multivar = GaussianMultivarFlattenHead(
                    nf=head_nf,
                    pred_len=cfg.pred_len,
                    enc_in=cfg.enc_in,
                    head_dropout=cfg.head_dropout,
                )
            else:
                self.output_projection_multivar = MultivarFlattenHead(
                    nf=head_nf,
                    pred_len=cfg.pred_len,
                    enc_in=cfg.enc_in,
                    head_dropout=cfg.head_dropout,
                )

        act = (cfg.pred_activation or "none").lower()
        if act == "sigmoid":
            self.pred_act: Optional[nn.Module] = nn.Sigmoid()
        elif act == "tanh":
            self.pred_act = nn.Tanh()
        else:
            self.pred_act = None

        # -------------------------- LLM output projection (patched) --------------------------
        d_ff = int(getattr(cfg, 'd_ff', 32))
        if bool(getattr(cfg, 'use_llm_output_proj', True)):
            drop = float(getattr(cfg, 'llm_out_proj_dropout', 0.0))
            self.llm_out_proj = nn.Sequential(
                nn.Linear(int(self.llm_hidden_size), d_ff),
                nn.GELU(),
                nn.LayerNorm(d_ff),
                nn.Dropout(drop),
            )
        else:
            if d_ff > int(self.llm_hidden_size):
                raise ValueError(
                    f"d_ff={d_ff} is larger than LLM hidden size={self.llm_hidden_size} while use_llm_output_proj=False"
                )
            self.llm_out_proj = None

        # -------------------------- RAG memory (optional) --------------------------
        self.rag_mode = (cfg.rag_mode or "none").lower()
        self.rag_topk = int(cfg.rag_topk)
        self.rag_keys: Optional[torch.Tensor] = None
        self.rag_stats: Optional[torch.Tensor] = None
        self.rag_proj: Optional[torch.Tensor] = None
        self.rag_L: Optional[int] = None
        self.rag_prefix_len = 0
        self.rag_soft_mlp: Optional[nn.Module] = None
        self.rag_soft_ln: Optional[nn.Module] = None
        self.rag_soft_dropout: Optional[nn.Module] = None

        if self.rag_mode != "none":
            if self.rag_mode not in {"knn", "soft"}:
                raise ValueError(f"Unknown rag_mode: {cfg.rag_mode}. Use 'none', 'knn', or 'soft'.")
            if not cfg.rag_memory_path:
                raise ValueError("rag_mode requires cfg.rag_memory_path.")
            if not os.path.exists(cfg.rag_memory_path):
                raise FileNotFoundError(f"rag_memory_path not found: {cfg.rag_memory_path}")

            payload = torch.load(cfg.rag_memory_path, map_location="cpu")
            if not isinstance(payload, dict) or "keys" not in payload:
                raise ValueError("Invalid RAG memory file: expect dict with key 'keys'.")

            # --- handle topm logic and meta ---
            meta = payload.get("meta", {})
            self.rag_key_type = str(getattr(cfg, "rag_key_type", "rp")).lower()
            self.rag_topm = int(getattr(cfg, "rag_topm", 8))
            self.rag_topm_score = str(getattr(cfg, "rag_topm_score", "diff")).lower()
            self.rag_var_embed_dim = int(getattr(cfg, "rag_var_embed_dim", 8))
            self.rag_topm_include_indices = bool(getattr(cfg, "rag_topm_include_indices", True))
            self.rag_var_embed = None

            if self.rag_key_type == "topm":
                self.rag_topm = int(meta.get("topm", self.rag_topm))
                self.rag_topm_score = str(meta.get("topm_score", self.rag_topm_score) or self.rag_topm_score).lower()
                self.rag_var_embed_dim = int(meta.get("var_embed_dim", self.rag_var_embed_dim))
                self.rag_topm_include_indices = bool(meta.get("topm_include_indices", self.rag_topm_include_indices))
                if self.rag_topm_include_indices and self.rag_var_embed_dim > 0:
                    ve = payload.get("var_embed", None)
                    if ve is not None:
                        self.rag_var_embed = ve.float()
                    else:
                        # fallback: regenerate deterministically
                        g = torch.Generator()
                        g.manual_seed(int(getattr(cfg, "rag_seed", 42)))
                        ve = torch.randn((int(cfg.enc_in), int(self.rag_var_embed_dim)), generator=g)
                        self.rag_var_embed = F.normalize(ve, dim=-1)

            keys = payload["keys"].float()
            stats = payload.get("stats", None)
            proj = payload.get("proj", None)
            L = payload.get("L", None)

            max_items = int(cfg.rag_max_items)
            if keys.shape[0] > max_items:
                keys = keys[:max_items]
                if stats is not None:
                    stats = stats[:max_items]

            keys = F.normalize(keys, dim=-1)
            self.rag_keys = keys
            self.rag_stats = stats.float() if stats is not None else None

            # stats normalization (used by bucket formatting + inconsistency gating)
            mu = payload.get("stat_mu", None)
            sigma = payload.get("stat_sigma", None)
            if mu is not None and sigma is not None:
                self.rag_stat_mu = mu.float()
                self.rag_stat_sigma = sigma.float()
            elif self.rag_stats is not None:
                self.rag_stat_mu = self.rag_stats.mean(dim=0)
                self.rag_stat_sigma = self.rag_stats.std(dim=0, unbiased=False).clamp_min(1e-6)

            if proj is not None:
                self.rag_proj = proj.float()
                self.rag_L = int(L) if L is not None else None
            else:
                # Rare fallback: rebuild projection if memory doesn't include it.
                g = torch.Generator()
                g.manual_seed(int(cfg.rag_seed))
                L_use = int(min(cfg.seq_len, 32) if L is None else L)
                self.rag_L = int(L_use)
                if self.rag_key_type == "topm":
                    M_use = int(min(max(1, self.rag_topm), cfg.enc_in))
                    in_dim = int(self.rag_L * M_use + (self.rag_var_embed_dim if self.rag_topm_include_indices else 0))
                else:
                    in_dim = int(self.rag_L * cfg.enc_in)
                self.rag_proj = torch.randn((in_dim, keys.shape[-1]), generator=g) / math.sqrt(max(1, in_dim))

            if self.rag_mode == "soft":
                key_dim = int(self.rag_keys.shape[-1])
                stat_dim = int(self.rag_stats.shape[-1]) if self.rag_stats is not None else 0
                in_dim = key_dim + stat_dim
                hid = max(128, min(512, in_dim * 2))
                self.rag_prefix_len = max(1, int(getattr(cfg, "rag_prefix_len", 4)))
                self.rag_soft_mlp = nn.Sequential(
                    nn.Linear(in_dim, hid),
                    nn.GELU(),
                    nn.Linear(hid, self.rag_prefix_len * self.llm_hidden_size),
                )
                self.rag_soft_ln = nn.LayerNorm(self.llm_hidden_size)
                self.rag_soft_dropout = nn.Dropout(float(getattr(cfg, "rag_prefix_dropout", 0.0)))

        # -------------------------- TSAD diagnostic soft-prefix (optional) --------------------------
        # These prefixes are designed to inject *numeric* diagnostic summaries into the frozen LLM
        # without relying on fragile number tokenization.
        self.diag_prefix_len = max(0, int(getattr(cfg, "diag_prefix_len", 0)))
        self.diag_prefix_share = bool(getattr(cfg, "diag_prefix_share", True))
        self.diag_prefix_dropout_p = float(getattr(cfg, "diag_prefix_dropout", 0.0))

        self.diag_top_m = max(1, int(getattr(cfg, "diag_top_m", 3)))
        self.diag_enable_corr = bool(getattr(cfg, "diag_enable_corr", False))
        self.diag_corr_top_pairs = max(0, int(getattr(cfg, "diag_corr_top_pairs", 2)))
        self.diag_enable_ms = bool(getattr(cfg, "diag_enable_ms", True))
        self.diag_ms_short_window = max(1, int(getattr(cfg, "diag_ms_short_window", 3)))
        self.diag_ms_long_window = max(self.diag_ms_short_window, int(getattr(cfg, "diag_ms_long_window", 7)))
        self.diag_ms_spike_thr = float(getattr(cfg, "diag_ms_spike_thr", 1.5))

        self.diag_jump_z = float(getattr(cfg, "diag_jump_z", 3.0))
        self.diag_drift_z = float(getattr(cfg, "diag_drift_z", 1.5))
        self.diag_stuck_ratio_thr = float(getattr(cfg, "diag_stuck_ratio", 0.8))

        self.diag_w_dev = float(getattr(cfg, "diag_w_dev", 1.0))
        self.diag_w_change = float(getattr(cfg, "diag_w_change", 1.0))
        self.diag_w_trend = float(getattr(cfg, "diag_w_trend", 0.5))
        self.diag_w_stuck = float(getattr(cfg, "diag_w_stuck", 0.5))

        # raw_dim is the number of original sensors (excluding optional MAS channels)
        self.raw_dim = int(getattr(cfg, "raw_dim", 0))
        if self.raw_dim <= 0:
            self.raw_dim = int(cfg.enc_in)
        self.mas_channels = int(getattr(cfg, "mas_channels", 4))

        # Diagnostic feature vector dimension (kept deterministic from config).
        # global(6) + ms(2) + corr(2+K) + per_var(8*M)
        self.diag_vec_dim = int(6 + 2 + (2 + self.diag_corr_top_pairs) + (8 * self.diag_top_m))

        self.diag_mlp: Optional[nn.Module] = None
        self.diag_ln: Optional[nn.Module] = None
        self.diag_dropout: Optional[nn.Module] = None
        if self.diag_prefix_len > 0:
            hid = max(128, min(512, self.diag_vec_dim * 2))
            self.diag_mlp = nn.Sequential(
                nn.Linear(self.diag_vec_dim, hid),
                nn.GELU(),
                nn.Linear(hid, self.diag_prefix_len * int(self.llm_hidden_size)),
            )
            self.diag_ln = nn.LayerNorm(int(self.llm_hidden_size))
            self.diag_dropout = nn.Dropout(self.diag_prefix_dropout_p)

        # debug (print once per model)
        self._debug_printed = False

    # -------------------------- RAG helpers --------------------------

    def _rag_compute_full_stats(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Compute compact TSAD-friendly stats from normalized inputs.

        Returns:
            stats: [B, 8] = (mean, std, trend, min, max, zmax, diff_mean, diff_max)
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
        zmax_all = x_norm.abs().amax(dim=(1, 2))

        if x_norm.shape[1] > 1:
            d = x_norm.diff(dim=1).abs()
            diff_mean = d.mean(dim=(1, 2))
            diff_max = d.amax(dim=(1, 2))
        else:
            diff_mean = torch.zeros_like(mean_all)
            diff_max = torch.zeros_like(mean_all)

        return torch.stack([mean_all, std_all, trend, min_all, max_all, zmax_all, diff_mean, diff_max], dim=-1)

    def _rag_query_stats(self, x_norm: torch.Tensor) -> torch.Tensor:
        """Compute query stats aligned to memory stats dimension (if available)."""
        full = self._rag_compute_full_stats(x_norm)
        if self.rag_stats is None:
            return full
        target_dim = int(self.rag_stats.shape[-1])
        if full.shape[-1] == target_dim:
            return full
        if full.shape[-1] > target_dim:
            return full[:, :target_dim]
        pad = torch.zeros((full.shape[0], target_dim - full.shape[-1]), device=full.device, dtype=full.dtype)
        return torch.cat([full, pad], dim=-1)

    def _rag_signature(self, x_norm: torch.Tensor) -> torch.Tensor:
        if self.rag_proj is None:
            raise RuntimeError("RAG enabled but rag_proj is None")
        B, T, C = x_norm.shape
        L = int(self.rag_L or min(T, 32))
        L = min(L, T)
        proj = self.rag_proj.to(x_norm.device)

        rag_key_type = str(getattr(self, "rag_key_type", "rp")).lower()
        if rag_key_type == "topm":
            M = int(min(max(1, int(getattr(self, "rag_topm", 8))), C))

            score_mode = str(getattr(self, "rag_topm_score", "diff")).lower()
            if score_mode == "diff":
                if T > 1:
                    score = x_norm.diff(dim=1).abs().mean(dim=1)
                else:
                    score = x_norm.abs().mean(dim=1)
            elif score_mode == "zmax":
                score = x_norm.abs().amax(dim=1)
            elif score_mode == "var":
                score = x_norm.var(dim=1, unbiased=False)
            else:
                raise ValueError(f"Unknown rag_topm_score: {score_mode}")

            idx = torch.topk(score, k=M, dim=1).indices  # [B, M]
            tail = x_norm[:, -L:, :]  # [B, L, C]
            idx_expand = idx.unsqueeze(1).expand(B, L, M)
            tail_sel = torch.gather(tail, dim=2, index=idx_expand)  # [B, L, M]
            flat = tail_sel.reshape(B, L * M)

            parts = [flat]
            if bool(getattr(self, "rag_topm_include_indices", True)) and getattr(self, "rag_var_embed", None) is not None:
                ve = self.rag_var_embed.to(x_norm.device)
                # tolerate minor mismatch (e.g., different enc_in); pad/trunc to current C
                if ve.shape[0] != C:
                    if ve.shape[0] > C:
                        ve = ve[:C]
                    else:
                        pad = torch.zeros((C - ve.shape[0], ve.shape[1]), device=ve.device, dtype=ve.dtype)
                        ve = torch.cat([ve, pad], dim=0)
                emb_sel = ve[idx]  # [B, M, E]
                emb = emb_sel.mean(dim=1)  # [B, E]
                parts.append(emb)

            vec = torch.cat(parts, dim=-1)
            # Defensive: allow for projection shape mismatch, but handle gracefully
            if proj.shape[0] != vec.shape[-1]:
                # Try to slice or pad vec to match proj.shape[0]
                if vec.shape[-1] > proj.shape[0]:
                    vec = vec[..., :proj.shape[0]]
                elif vec.shape[-1] < proj.shape[0]:
                    pad = torch.zeros((vec.shape[0], proj.shape[0] - vec.shape[-1]), device=vec.device, dtype=vec.dtype)
                    vec = torch.cat([vec, pad], dim=-1)
            return vec @ proj

        # default: rp key over tail x_norm
        x_tail = x_norm[:, -L:, :]
        flat = x_tail.reshape(B, L * C)
        if proj.shape[0] != flat.shape[-1]:
            # Try to slice or pad flat to match proj.shape[0]
            if flat.shape[-1] > proj.shape[0]:
                flat = flat[..., :proj.shape[0]]
            elif flat.shape[-1] < proj.shape[0]:
                pad = torch.zeros((flat.shape[0], proj.shape[0] - flat.shape[-1]), device=flat.device, dtype=flat.dtype)
                flat = torch.cat([flat, pad], dim=-1)
        return flat @ proj

    @staticmethod
    def _rag_bucket3(z: float, th: float = 0.5) -> str:
        if z > th:
            return "HIGH"
        if z < -th:
            return "LOW"
        return "MID"

    def _rag_reference_lines(self, x_norm: torch.Tensor) -> List[str]:
        """kNN-RAG: convert retrieved windows into a *prompt-friendly* reference line."""
        if self.rag_keys is None:
            return [""] * x_norm.shape[0]

        B = x_norm.shape[0]
        sig = self._rag_signature(x_norm)
        sig = F.normalize(sig, dim=-1)
        keys = self.rag_keys.to(x_norm.device)
        sims = sig @ keys.t()

        k = max(1, int(self.rag_topk))
        sims_topk, idx = torch.topk(sims, k=min(k, sims.shape[-1]), dim=-1)

        if self.rag_stats is None:
            # still return a short hint (and optionally gate it)
            lines = []
            for b in range(B):
                top1 = float(sims_topk[b, 0].item()) if sims_topk.numel() > 0 else 0.0
                if bool(getattr(self, "rag_knn_use_gate", False)) and top1 < float(getattr(self, "rag_knn_sim_th", 0.2)):
                    lines.append("")
                else:
                    lines.append("Reference normal: retrieved similar normal windows.")
            return lines

        stats = self.rag_stats.to(x_norm.device)
        sel = stats[idx]
        agg = sel.mean(dim=1)  # [B, S]

        fmt = str(getattr(self, "rag_knn_format", "numeric") or "numeric").lower()
        use_gate = bool(getattr(self, "rag_knn_use_gate", False))
        sim_th = float(getattr(self, "rag_knn_sim_th", 0.2))
        zth = float(getattr(self, "rag_bucket_zth", 0.5))

        mu = self.rag_stat_mu.to(x_norm.device) if self.rag_stat_mu is not None else None
        sigma = self.rag_stat_sigma.to(x_norm.device) if self.rag_stat_sigma is not None else None

        lines: List[str] = []
        for b in range(B):
            top1 = float(sims_topk[b, 0].item()) if sims_topk.numel() > 0 else 0.0
            if use_gate and top1 < sim_th:
                lines.append("")
                continue

            s = agg[b]
            S = int(s.numel())

            if fmt == "bucket":
                # convert to z-normalized buckets for better tokenization stability
                if mu is not None and sigma is not None and mu.numel() == S and sigma.numel() == S:
                    z = (s - mu) / (sigma + 1e-6)
                else:
                    # fallback: per-sample z-score
                    z = (s - s.mean()) / (s.std(unbiased=False) + 1e-6)

                # dimensions: 0 mean, 1 std, 2 trend, 3 min, 4 max, 5 zmax, 6 diff_mean, 7 diff_max
                trend_cat = "UP" if (S > 2 and float(s[2].item()) > 0) else ("DOWN" if (S > 2 and float(s[2].item()) < 0) else "FLAT")
                range_cat = "UNK"
                if S > 4:
                    rng = float((s[4] - s[3]).item())
                    # normalize range using z-score if possible (use max dim if present)
                    if mu is not None and sigma is not None and mu.numel() > 4 and sigma.numel() > 4:
                        rng_mu = float((mu[4] - mu[3]).item())
                        rng_sigma = float((sigma[4].abs() + sigma[3].abs()).item()) + 1e-6
                        rng_z = (rng - rng_mu) / rng_sigma
                    else:
                        rng_z = rng
                    range_cat = self._rag_bucket3(float(rng_z), th=zth)

                spike_cat = "UNK"
                if S > 5:
                    spike_cat = self._rag_bucket3(float(z[5].item()), th=zth)

                vol_cat = "UNK"
                if S > 6:
                    vol_cat = self._rag_bucket3(float(z[6].item()), th=zth)

                if top1 >= sim_th + 0.10:
                    sim_cat = "HIGH"
                elif top1 >= sim_th:
                    sim_cat = "MID"
                else:
                    sim_cat = "LOW"

                lines.append(f"RefNormal: SIM={sim_cat}, VOL={vol_cat}, SPIKE={spike_cat}, TREND={trend_cat}, RANGE={range_cat}.")
                continue

            # numeric (default): keep it short to avoid prompt bloat
            mean_v = float(s[0].item()) if S > 0 else 0.0
            std_v = float(s[1].item()) if S > 1 else 0.0
            trend_v = float(s[2].item()) if S > 2 else 0.0
            min_v = float(s[3].item()) if S > 3 else 0.0
            max_v = float(s[4].item()) if S > 4 else 0.0
            zmax_v = float(s[5].item()) if S > 5 else None
            diff_v = float(s[6].item()) if S > 6 else None

            parts = [f"RefNormal: trend≈{trend_v:.3f}", f"range≈[{min_v:.3f},{max_v:.3f}]"]
            if zmax_v is not None:
                parts.append(f"zmax≈{zmax_v:.3f}")
            if diff_v is not None:
                parts.append(f"diff≈{diff_v:.3f}")
            # keep mean/std only if stats are informative (optional)
            if S >= 2:
                parts.append(f"mean≈{mean_v:.3f},std≈{std_v:.3f}")
            parts.append(f"sim≈{top1:.3f}")
            lines.append(" ".join(parts) + ".")
        return lines

    def _rag_compute_gate(self, x_norm: torch.Tensor, sims_topk: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        """Compute per-sample gate \in [0,1] for soft-RAG prefix injection."""
        mode = str(getattr(self, "rag_gate_mode", "none") or "none").lower()
        B = int(x_norm.shape[0])
        if mode in {"none", "off", ""}:
            return torch.ones((B,), device=x_norm.device, dtype=x_norm.dtype)

        top1 = sims_topk[:, 0]
        top2 = sims_topk[:, 1] if sims_topk.shape[1] > 1 else top1
        margin = top1 - top2

        gate = torch.ones_like(top1)
        conf_th = float(getattr(self, "rag_gate_conf_th", 0.0))
        conf_tau = float(getattr(self, "rag_gate_conf_tau", 0.1)) + 1e-6

        if mode in {"margin", "margin_incon"}:
            gate = gate * torch.sigmoid((margin - conf_th) / conf_tau)
        elif mode in {"top1", "top1_incon"}:
            gate = gate * torch.sigmoid((top1 - conf_th) / conf_tau)
        elif mode == "incon":
            # no similarity gate
            pass
        else:
            # unknown -> no gating
            return torch.ones((B,), device=x_norm.device, dtype=x_norm.dtype)

        # Inconsistency gate: disable RAG when query stats deviate from retrieved normal stats
        if ("incon" in mode) or (mode == "incon"):
            if self.rag_stats is not None and self.rag_stat_sigma is not None:
                st = self.rag_stats.to(x_norm.device)
                ref = st[idx].mean(dim=1)  # [B, S]
                q = self._rag_query_stats(x_norm)  # [B, S]
                sigma = self.rag_stat_sigma.to(x_norm.device)
                if sigma.numel() == ref.shape[-1]:
                    diff = torch.abs((q - ref) / (sigma + 1e-6)).mean(dim=-1)
                else:
                    diff = torch.abs(q - ref).mean(dim=-1)
                incon_th = float(getattr(self, "rag_gate_incon_th", 1.0))
                incon_tau = float(getattr(self, "rag_gate_incon_tau", 0.5)) + 1e-6
                gate = gate * torch.sigmoid((incon_th - diff) / incon_tau)

        # Suspiciousness gate: large zmax/diff -> reduce/disable RAG (avoid explaining away anomalies)
        if self.rag_stat_mu is not None and self.rag_stat_sigma is not None:
            q = self._rag_query_stats(x_norm)
            S = int(q.shape[-1])
            mu = self.rag_stat_mu.to(x_norm.device)
            sigma = self.rag_stat_sigma.to(x_norm.device)

            sus = torch.zeros_like(gate)
            used = False
            if S > 5 and mu.numel() > 5 and sigma.numel() > 5:
                zmax = (q[:, 5] - mu[5]) / (sigma[5] + 1e-6)
                sus = torch.maximum(sus, zmax)
                used = True
            if S > 6 and mu.numel() > 6 and sigma.numel() > 6:
                dmean = (q[:, 6] - mu[6]) / (sigma[6] + 1e-6)
                sus = torch.maximum(sus, dmean)
                used = True

            if used:
                sus_th = float(getattr(self, "rag_gate_suspect_th", 2.5))
                sus_tau = float(getattr(self, "rag_gate_suspect_tau", 0.5)) + 1e-6
                gate = gate * torch.sigmoid((sus_th - sus) / sus_tau)

        gmin = float(getattr(self, "rag_gate_min", 0.0))
        gmax = float(getattr(self, "rag_gate_max", 1.0))
        gate = gate.clamp(min=gmin, max=gmax)

        # optional debug (enable via env)
        if os.getenv("LLM_TSAD_DEBUG_RAG", "0") == "1":
            # print occasionally to avoid log spam
            step = int(getattr(self, "_rag_debug_step", 0))
            if step % 200 == 0:
                print(
                    f"[RAG gate] mode={mode} mean={float(gate.mean().item()):.3f} "
                    f"min={float(gate.min().item()):.3f} max={float(gate.max().item()):.3f}"
                )
            setattr(self, "_rag_debug_step", step + 1)

        return gate

    # -------------------------- TSAD diagnostic helpers --------------------------

    @staticmethod
    def _one_hot(ids: torch.Tensor, num_classes: int) -> torch.Tensor:
        """Simple one-hot on the last dim."""
        if ids.numel() == 0:
            return torch.zeros((*ids.shape, num_classes), device=ids.device, dtype=torch.float32)
        oh = torch.zeros((*ids.shape, num_classes), device=ids.device, dtype=torch.float32)
        return oh.scatter_(-1, ids.long().unsqueeze(-1), 1.0)

    def _compute_tsad_diagnostics(self, x_norm: torch.Tensor) -> Dict[str, Any]:
        """Compute per-window diagnostic signals used by TSAD-PaP++.

        Returns a dict with:
          - diag_vec:   Tensor [B, D]
          - top_idx:   LongTensor [B, M] (indices in raw variable space)
          - top_types: LongTensor [B, M] (0 jump / 1 drift / 2 stuck / 3 noise)
          - top_stats: Tensor [B, M, 4]   (dev_z, change_z, trend_z, stuck_ratio)
          - corr_pairs: List[List[Tuple[int,int,float]]] (optional)
          - ms_summary: List[str] (optional)
        """

        B, T, C_all = x_norm.shape
        raw_dim = min(int(getattr(self, 'raw_dim', C_all)), C_all)
        x_raw = x_norm[:, :, :raw_dim]

        eps = 1e-6
        M = max(1, int(getattr(self, 'diag_top_m', 3)))
        M = min(M, raw_dim)

        # basic stats per variable
        med = x_raw.median(dim=1).values  # [B,raw]
        last = x_raw[:, -1, :]
        first = x_raw[:, 0, :]
        std = x_raw.std(dim=1, unbiased=False) + eps

        dev_z = (last - med).abs() / std

        diff = x_raw[:, 1:, :] - x_raw[:, :-1, :]
        diff_std = diff.std(dim=1, unbiased=False) + eps
        last_diff = diff[:, -1, :].abs()
        change_z = last_diff / diff_std

        slope = diff.mean(dim=1)
        trend_z = slope.abs() / diff_std

        # stuck ratio: fraction of very small changes
        stuck_eps = 0.01 * std.unsqueeze(1) + eps
        stuck_ratio = (diff.abs() < stuck_eps).float().mean(dim=1)

        # combined suspect score
        score = (
            float(getattr(self, 'diag_w_dev', 1.0)) * dev_z
            + float(getattr(self, 'diag_w_change', 1.0)) * change_z
            + float(getattr(self, 'diag_w_trend', 0.5)) * trend_z
            + float(getattr(self, 'diag_w_stuck', 0.5)) * stuck_ratio
        )

        top_vals, top_idx = torch.topk(score, k=M, dim=-1, largest=True, sorted=True)

        # gather stats for top-M
        def _gather(src: torch.Tensor) -> torch.Tensor:
            return torch.gather(src, dim=-1, index=top_idx)

        dev_top = _gather(dev_z)
        chg_top = _gather(change_z)
        trd_top = _gather(trend_z)
        stk_top = _gather(stuck_ratio)
        top_stats = torch.stack([dev_top, chg_top, trd_top, stk_top], dim=-1)  # [B,M,4]

        # change type classification
        jump_z = float(getattr(self, 'diag_jump_z', 3.0))
        drift_z = float(getattr(self, 'diag_drift_z', 1.5))
        stuck_thr = float(getattr(self, 'diag_stuck_ratio_thr', 0.8))

        top_types = torch.full((B, M), 3, device=x_norm.device, dtype=torch.long)  # noise=3
        is_jump = (chg_top >= jump_z) | (dev_top >= jump_z)
        is_stuck = (stk_top >= stuck_thr) & (~is_jump)
        is_drift = (trd_top >= drift_z) & (~is_jump) & (~is_stuck)
        top_types = torch.where(is_jump, torch.zeros_like(top_types), top_types)
        top_types = torch.where(is_drift, torch.ones_like(top_types), top_types)
        top_types = torch.where(is_stuck, torch.full_like(top_types, 2), top_types)

        # correlation break (optional; computed on top-M only)
        corr_pairs: List[List[Tuple[int, int, float]]] = [[] for _ in range(B)]
        corr_feat = torch.zeros((B, 2 + int(getattr(self, 'diag_corr_top_pairs', 2))), device=x_norm.device)
        if bool(getattr(self, 'diag_enable_corr', False)) and M >= 2 and T >= 4:
            K = max(0, int(getattr(self, 'diag_corr_top_pairs', 2)))
            half = T // 2

            for b in range(B):
                idx_b = top_idx[b]  # [M]
                z1 = x_raw[b, :half, :].index_select(dim=-1, index=idx_b)  # [L1,M]
                z2 = x_raw[b, half:, :].index_select(dim=-1, index=idx_b)  # [L2,M]

                def _corr(z: torch.Tensor) -> torch.Tensor:
                    zc = z - z.mean(dim=0, keepdim=True)
                    cov = (zc.t() @ zc) / max(1, (zc.shape[0] - 1))
                    s = zc.std(dim=0, unbiased=False) + eps
                    return cov / (s[:, None] * s[None, :] + eps)

                c1 = _corr(z1)
                c2 = _corr(z2)
                cd = (c2 - c1).abs()

                # upper triangle indices
                iu, ju = torch.triu_indices(M, M, offset=1)
                diffs = cd[iu, ju]
                if diffs.numel() > 0:
                    topk = min(max(1, K), diffs.numel())
                    vals, pos = torch.topk(diffs, k=topk, largest=True, sorted=True)
                    pairs = []
                    for vv, pp in zip(vals.tolist(), pos.tolist()):
                        i = int(iu[pp].item())
                        j = int(ju[pp].item())
                        pairs.append((int(idx_b[i].item()), int(idx_b[j].item()), float(vv)))
                    corr_pairs[b] = pairs

                    corr_feat[b, 0] = diffs.max()
                    corr_feat[b, 1] = diffs.mean()
                    for kk in range(K):
                        if kk < len(vals):
                            corr_feat[b, 2 + kk] = vals[kk]
        else:
            # keep zeros
            pass

        # multi-scale (optional)
        ms_feat = torch.zeros((B, 2), device=x_norm.device)
        ms_summary: List[str] = ["" for _ in range(B)]
        if bool(getattr(self, 'diag_enable_ms', True)) and T >= 4:
            w_s = max(1, int(getattr(self, 'diag_ms_short_window', 3)))
            w_l = max(w_s, int(getattr(self, 'diag_ms_long_window', 7)))
            w_s = min(w_s, T)
            w_l = min(w_l, T)

            # simple moving average via conv1d
            def _ma(z: torch.Tensor, w: int) -> torch.Tensor:
                # z: [B,T,M]
                if w <= 1:
                    return z
                # [B,M,T]
                zt = z.permute(0, 2, 1)
                k = torch.ones((zt.shape[1], 1, w), device=zt.device, dtype=zt.dtype) / float(w)
                out = F.conv1d(zt, k, padding=w - 1, groups=zt.shape[1])
                out = out[:, :, :T]
                return out.permute(0, 2, 1)

            # only compute for top-M (cheaper)
            z_top = torch.gather(x_raw, dim=-1, index=top_idx.unsqueeze(1).expand(B, T, M))  # [B,T,M]
            ma_s = _ma(z_top, w_s)
            ma_l = _ma(z_top, w_l)
            resid = z_top - ma_s
            drift = ma_s - ma_l
            resid_std = resid.std(dim=1, unbiased=False)
            drift_std = drift.std(dim=1, unbiased=False)
            spike_ratio = (resid_std.mean(dim=1) / (drift_std.mean(dim=1) + eps)).clamp(min=0.0, max=50.0)
            drift_energy = drift_std.mean(dim=1)
            ms_feat[:, 0] = spike_ratio
            ms_feat[:, 1] = drift_energy

            thr = float(getattr(self, 'diag_ms_spike_thr', 1.5))
            for b in range(B):
                ms_summary[b] = "spike-like" if float(spike_ratio[b].item()) >= thr else "drift-like"

        # global features
        g_mean = x_raw.mean(dim=(1, 2))
        g_std = x_raw.std(dim=(1, 2), unbiased=False)
        g_min = x_raw.amin(dim=(1, 2))
        g_max = x_raw.amax(dim=(1, 2))
        g_abs_diff = diff.abs().mean(dim=(1, 2))
        g_last_delta = last_diff.mean(dim=1)
        global_feat = torch.stack([g_mean, g_std, g_min, g_max, g_abs_diff, g_last_delta], dim=-1)  # [B,6]

        # per-var packed
        type_oh = self._one_hot(top_types, 4)  # [B,M,4]
        per_var = torch.cat([top_stats, type_oh], dim=-1)  # [B,M,8]
        per_var_flat = per_var.reshape(B, M * 8)

        diag_vec = torch.cat([global_feat, ms_feat, corr_feat, per_var_flat], dim=-1)  # [B,D]
        # pad/truncate to diag_vec_dim (defensive)
        D_target = int(getattr(self, 'diag_vec_dim', diag_vec.shape[-1]))
        if diag_vec.shape[-1] < D_target:
            diag_vec = F.pad(diag_vec, (0, D_target - diag_vec.shape[-1]))
        elif diag_vec.shape[-1] > D_target:
            diag_vec = diag_vec[:, :D_target]

        return {
            'diag_vec': diag_vec,
            'top_idx': top_idx,
            'top_types': top_types,
            'top_stats': top_stats,
            'corr_pairs': corr_pairs,
            'ms_summary': ms_summary,
            'top_scores': top_vals,
        }

    # -------------------------- prompt helpers --------------------------

    def _build_prompt_list_channel(self, x_norm: torch.Tensor, diag: Optional[Dict[str, Any]] = None) -> List[str]:
        """Build prompts for channel mode.

        Returns a list of length (B*C). Each (b,c) gets its own prompt.
        """
        mode = (getattr(self.cfg, "prompt_mode", "none") or "none").lower()
        B, _T, C = x_norm.shape
        if mode == "none":
            return ["" for _ in range(B * C)]

        # TSAD-PaP++ prompt modes
        if mode in {"tsad_short", "tsad", "tsad_hybrid"}:
            if diag is None:
                diag = self._compute_tsad_diagnostics(x_norm)

            desc = (self.dataset_description or "").strip()
            rag_lines = self._rag_reference_lines(x_norm) if self.rag_mode == "knn" else [""] * B

            type_names = ["jump", "drift", "stuck", "noise"]
            top_idx = diag["top_idx"].detach().cpu()
            top_types = diag["top_types"].detach().cpu()
            top_stats = diag["top_stats"].detach().cpu()
            corr_pairs = diag.get("corr_pairs", [[] for _ in range(B)])
            ms_summary = diag.get("ms_summary", ["" for _ in range(B)])
            top_m = top_idx.shape[1]

            # per-channel basic stats (optional)
            min_values = x_norm.min(dim=1).values
            max_values = x_norm.max(dim=1).values
            med_values = x_norm.median(dim=1).values
            trend = x_norm.diff(dim=1).sum(dim=1)
            if mode in {"tsad", "tsad_hybrid"} and int(getattr(self.cfg, "top_k_lags", 0)) > 0:
                lags: torch.Tensor = calcute_lags_fft(x_norm, top_k=int(getattr(self.cfg, "top_k_lags", 0)))
            else:
                lags = torch.zeros((B, 0), device=x_norm.device, dtype=torch.long)

            prompts: List[str] = []
            for b in range(B):
                # suspect list string
                suspects_short = []
                suspects_long = []
                for r in range(top_m):
                    vid = int(top_idx[b, r].item())
                    t_id = int(top_types[b, r].item())
                    dev, chg, trd, stk = [float(x) for x in top_stats[b, r].tolist()]
                    if mode == "tsad_short":
                        suspects_short.append(f"v{vid}:{type_names[t_id]}")
                    else:
                        suspects_long.append(
                            f"v{vid}:{type_names[t_id]}(dev_z={dev:.2f},chg_z={chg:.2f},trd_z={trd:.2f},stuck={stk:.2f})"
                        )

                # type histogram
                hist = {name: 0 for name in type_names}
                for r in range(top_m):
                    hist[type_names[int(top_types[b, r].item())]] += 1

                corr_line = ""
                if bool(getattr(self, 'diag_enable_corr', False)) and corr_pairs and len(corr_pairs[b]) > 0:
                    pair_str = "; ".join([f"(v{i},v{j}) Δcorr={d:.2f}" for (i, j, d) in corr_pairs[b]])
                    corr_line = f"Corr-break (half-window): {pair_str}."

                ms_line = ""
                if bool(getattr(self, 'diag_enable_ms', True)) and ms_summary[b]:
                    ms_line = f"Multi-scale signature: {ms_summary[b]} (spike_vs_drift)."

                base_pieces: List[str] = []
                if desc:
                    base_pieces.append(desc)
                if rag_lines[b]:
                    base_pieces.append(rag_lines[b])

                base_pieces.append(
                    "Task: Forecast the next values under NORMAL behavior to support anomaly diagnosis. "
                    "Use the diagnostic hints to focus on likely abnormal variables and patterns."
                )

                if mode == "tsad_short":
                    base_pieces.append(
                        "Window diagnostics: suspect variables(top-M)=" + ", ".join(suspects_short) + "."
                    )
                else:
                    base_pieces.append(
                        "Window diagnostics: suspect variables(top-M)=" + ", ".join(suspects_long) + "."
                    )
                base_pieces.append(
                    "Change-type histogram among suspects: "
                    + ", ".join([f"{name}={hist[name]}" for name in type_names])
                    + "."
                )
                if corr_line:
                    base_pieces.append(corr_line)
                if ms_line:
                    base_pieces.append(ms_line)

                # For channel mode we add a per-channel line so the LLM knows which variable is being patched.
                for c in range(C):
                    pieces = list(base_pieces)
                    # mark whether this channel is among suspects (raw variables only)
                    if c < int(getattr(self, 'raw_dim', C)):
                        in_sus = bool((top_idx[b] == c).any().item())
                        pieces.append(f"Focus variable: v{c}. In suspects={in_sus}.")
                    else:
                        pieces.append(f"Focus variable: aux_channel_{c} (e.g., MAS/derived).")

                    if mode in {"tsad", "tsad_hybrid"}:
                        pieces.append(
                            f"Focus stats: min={min_values[b, c].item():.3f}, max={max_values[b, c].item():.3f}, "
                            f"median={med_values[b, c].item():.3f}, trend={trend[b, c].item():.3f}."
                        )
                        if mode == "tsad_hybrid" and lags.numel() > 0:
                            pieces.append(f"Top lags={lags[b].tolist()}.")

                    prompts.append("\n".join(pieces))
            return prompts

        min_values = x_norm.min(dim=1).values
        max_values = x_norm.max(dim=1).values
        med_values = x_norm.median(dim=1).values
        trend = x_norm.diff(dim=1).sum(dim=1)

        if mode in {"stats", "stats_short"} and int(getattr(self.cfg, "top_k_lags", 0)) > 0:
            lags: torch.Tensor = calcute_lags_fft(x_norm, top_k=int(getattr(self.cfg, "top_k_lags", 0)))
        else:
            lags = torch.zeros((B, 0), device=x_norm.device, dtype=torch.long)

        desc = ""
        if mode in {"dataset", "stats", "stats_short"}:
            desc = (self.dataset_description or "").strip()

        # Only knn-RAG injects text reference lines.
        rag_lines = self._rag_reference_lines(x_norm) if self.rag_mode == "knn" else [""] * B

        prompts: List[str] = []
        for b in range(B):
            for c in range(C):
                pieces: List[str] = []
                if desc:
                    pieces.append(desc)
                if rag_lines[b]:
                    pieces.append(rag_lines[b])

                if getattr(self.cfg, "prompt_domain", "anomaly_detection") == "anomaly_detection":
                    pieces.append("Task: Forecast the next values under normal behavior to help anomaly detection.")
                else:
                    pieces.append("Task: Forecast the next values.")

                if mode in {"stats", "stats_short"}:
                    pieces.append(
                        f"Input stats: min={min_values[b, c].item():.3f}, max={max_values[b, c].item():.3f}, "
                        f"median={med_values[b, c].item():.3f}."
                    )
                    pieces.append(f"Trend={trend[b, c].item():.3f}.")
                    if mode == "stats" and lags.numel() > 0:
                        pieces.append(f"Top lags={lags[b].tolist()}.")

                prompts.append("\n".join(pieces))
        return prompts

    def _build_prompt_list_series(self, x_norm: torch.Tensor, diag: Optional[Dict[str, Any]] = None) -> List[str]:
        """Build prompts for multivariate tokenization.

        Returns a list of length B (one prompt per sample).
        """
        mode = (getattr(self.cfg, "prompt_mode", "none") or "none").lower()
        B, _T, _C = x_norm.shape
        if mode == "none":
            return ["" for _ in range(B)]

        if mode in {"tsad_short", "tsad", "tsad_hybrid"}:
            if diag is None:
                diag = self._compute_tsad_diagnostics(x_norm)

            desc = (self.dataset_description or "").strip()
            rag_lines = self._rag_reference_lines(x_norm) if self.rag_mode == "knn" else [""] * B

            type_names = ["jump", "drift", "stuck", "noise"]
            top_idx = diag["top_idx"].detach().cpu()
            top_types = diag["top_types"].detach().cpu()
            top_stats = diag["top_stats"].detach().cpu()
            corr_pairs = diag.get("corr_pairs", [[] for _ in range(B)])
            ms_summary = diag.get("ms_summary", ["" for _ in range(B)])
            top_m = top_idx.shape[1]

            # coarse global stats for hybrid
            min_c = x_norm.min(dim=1).values
            max_c = x_norm.max(dim=1).values
            med_c = x_norm.median(dim=1).values
            trend_c = x_norm.diff(dim=1).sum(dim=1)
            min_v = min_c.mean(dim=1)
            max_v = max_c.mean(dim=1)
            med_v = med_c.mean(dim=1)
            trend_v = trend_c.mean(dim=1)
            if mode == "tsad_hybrid" and int(getattr(self.cfg, "top_k_lags", 0)) > 0:
                x_mean = x_norm.mean(dim=2, keepdim=True)
                lags: torch.Tensor = calcute_lags_fft(x_mean, top_k=int(getattr(self.cfg, "top_k_lags", 0)))
            else:
                lags = torch.zeros((B, 0), device=x_norm.device, dtype=torch.long)

            prompts: List[str] = []
            for b in range(B):
                suspects_short = []
                suspects_long = []
                for r in range(top_m):
                    vid = int(top_idx[b, r].item())
                    t_id = int(top_types[b, r].item())
                    dev, chg, trd, stk = [float(x) for x in top_stats[b, r].tolist()]
                    if mode == "tsad_short":
                        suspects_short.append(f"v{vid}:{type_names[t_id]}")
                    else:
                        suspects_long.append(
                            f"v{vid}:{type_names[t_id]}(dev_z={dev:.2f},chg_z={chg:.2f},trd_z={trd:.2f},stuck={stk:.2f})"
                        )

                hist = {name: 0 for name in type_names}
                for r in range(top_m):
                    hist[type_names[int(top_types[b, r].item())]] += 1

                corr_line = ""
                if bool(getattr(self, 'diag_enable_corr', False)) and corr_pairs and len(corr_pairs[b]) > 0:
                    pair_str = "; ".join([f"(v{i},v{j}) Δcorr={d:.2f}" for (i, j, d) in corr_pairs[b]])
                    corr_line = f"Corr-break (half-window): {pair_str}."

                ms_line = ""
                if bool(getattr(self, 'diag_enable_ms', True)) and ms_summary[b]:
                    ms_line = f"Multi-scale signature: {ms_summary[b]} (spike_vs_drift)."

                pieces: List[str] = []
                if desc:
                    pieces.append(desc)
                if rag_lines[b]:
                    pieces.append(rag_lines[b])
                pieces.append(
                    "Task: Forecast the next values under NORMAL behavior to support anomaly diagnosis. "
                    "Use diagnostic hints to focus on likely abnormal variables and patterns."
                )
                if mode == "tsad_short":
                    pieces.append("Window diagnostics: suspect variables(top-M)=" + ", ".join(suspects_short) + ".")
                else:
                    pieces.append("Window diagnostics: suspect variables(top-M)=" + ", ".join(suspects_long) + ".")
                pieces.append(
                    "Change-type histogram among suspects: "
                    + ", ".join([f"{name}={hist[name]}" for name in type_names])
                    + "."
                )
                if corr_line:
                    pieces.append(corr_line)
                if ms_line:
                    pieces.append(ms_line)

                if mode == "tsad_hybrid":
                    pieces.append(
                        f"Input stats(avg over channels): min={min_v[b].item():.3f}, max={max_v[b].item():.3f}, "
                        f"median={med_v[b].item():.3f}, trend={trend_v[b].item():.3f}."
                    )
                    if lags.numel() > 0:
                        pieces.append(f"Top lags={lags[b].tolist()}.")

                prompts.append("\n".join(pieces))
            return prompts

        min_c = x_norm.min(dim=1).values
        max_c = x_norm.max(dim=1).values
        med_c = x_norm.median(dim=1).values
        trend_c = x_norm.diff(dim=1).sum(dim=1)

        min_v = min_c.mean(dim=1)
        max_v = max_c.mean(dim=1)
        med_v = med_c.mean(dim=1)
        trend_v = trend_c.mean(dim=1)

        if mode in {"stats", "stats_short"} and int(getattr(self.cfg, "top_k_lags", 0)) > 0:
            x_mean = x_norm.mean(dim=2, keepdim=True)
            lags: torch.Tensor = calcute_lags_fft(x_mean, top_k=int(getattr(self.cfg, "top_k_lags", 0)))
        else:
            lags = torch.zeros((B, 0), device=x_norm.device, dtype=torch.long)

        desc = ""
        if mode in {"dataset", "stats", "stats_short"}:
            desc = (self.dataset_description or "").strip()

        rag_lines = self._rag_reference_lines(x_norm) if self.rag_mode == "knn" else [""] * B

        prompts: List[str] = []
        for b in range(B):
            pieces: List[str] = []
            if desc:
                pieces.append(desc)
            if rag_lines[b]:
                pieces.append(rag_lines[b])

            if getattr(self.cfg, "prompt_domain", "anomaly_detection") == "anomaly_detection":
                pieces.append("Task: Forecast the next values under normal behavior to help anomaly detection.")
            else:
                pieces.append("Task: Forecast the next values.")

            if mode in {"stats", "stats_short"}:
                pieces.append(
                    f"Input stats (avg over channels): min={min_v[b].item():.3f}, max={max_v[b].item():.3f}, "
                    f"median={med_v[b].item():.3f}."
                )
                pieces.append(f"Trend(avg)={trend_v[b].item():.3f}.")
                if mode == "stats" and lags.numel() > 0:
                    pieces.append(f"Top lags={lags[b].tolist()}.")

            prompts.append("\n".join(pieces))
        return prompts

    def _prompt_max_len(self) -> int:
        """Max prompt token length after reserving space for patch tokens and optional prefixes."""
        reserved = (
            int(self.patch_nums)
            + int(getattr(self, "rag_prefix_len", 0))
            + int(getattr(self, "diag_prefix_len", 0))
            + 4
        )
        max_for_prompt = max(8, int(self.llm_max_positions) - reserved)
        return int(min(int(getattr(self.cfg, "prompt_max_length", 512)), max_for_prompt))

    def _rag_soft_prefix_embeddings(self, x_norm: torch.Tensor) -> Optional[torch.Tensor]:
        """Return a learnable, retrieval-conditioned prefix in LLM embedding space.

        Only used when rag_mode == 'soft'. Output: [B, prefix_len, llm_hidden_size].
        """

        if self.rag_mode != "soft" or self.rag_soft_mlp is None or self.rag_keys is None:
            return None

        B = int(x_norm.shape[0])
        sig = self._rag_signature(x_norm)
        sig = F.normalize(sig, dim=-1)
        keys = self.rag_keys.to(x_norm.device)
        sims = sig @ keys.t()
        k = max(1, int(self.rag_topk))
        _, idx = torch.topk(sims, k=min(k, sims.shape[-1]), dim=-1)
        key_sel = keys[idx].mean(dim=1)

        if self.rag_stats is not None:
            st = self.rag_stats.to(x_norm.device)
            st_sel = st[idx].mean(dim=1)
            z = torch.cat([key_sel, st_sel], dim=-1)
        else:
            z = key_sel

        prefix = self.rag_soft_mlp(z)
        prefix = prefix.view(B, int(self.rag_prefix_len), int(self.llm_hidden_size))
        if self.rag_soft_ln is not None:
            prefix = self.rag_soft_ln(prefix)
        if self.rag_soft_dropout is not None:
            prefix = self.rag_soft_dropout(prefix)
        return prefix

    def forward(self, x_enc: torch.Tensor) -> torch.Tensor:
        if x_enc.dim() != 3:
            raise ValueError(f"TimeLLMForecast expects [B,T,C], got {tuple(x_enc.shape)}")
        B, T, C = x_enc.shape
        if T != self.cfg.seq_len:
            raise ValueError(f"seq_len mismatch: cfg.seq_len={self.cfg.seq_len}, got T={T}")
        if C != self.cfg.enc_in:
            raise ValueError(f"enc_in mismatch: cfg.enc_in={self.cfg.enc_in}, got C={C}")

        x_norm = self.normalize_layer(x_enc, "norm")

        # Compute TSAD diagnostics once (reused by prompt + conditional soft-prefix).
        mode = (getattr(self.cfg, "prompt_mode", "none") or "none").lower()
        need_diag = (mode in {"tsad_short", "tsad", "tsad_hybrid"}) or (int(getattr(self, "diag_prefix_len", 0)) > 0)
        diag: Optional[Dict[str, Any]] = self._compute_tsad_diagnostics(x_norm) if need_diag else None

        if self.patch_mode == "channel":
            prompts = self._build_prompt_list_channel(x_norm, diag=diag)
        else:
            prompts = self._build_prompt_list_series(x_norm, diag=diag)

        max_prompt_len = self._prompt_max_len()
        tokenized = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_prompt_len,
        )
        tokenized = {k: v.to(x_norm.device) for k, v in tokenized.items()}
        if "attention_mask" not in tokenized:
            tokenized["attention_mask"] = torch.ones_like(tokenized["input_ids"], dtype=torch.long)
        prompt_attn_mask = tokenized["attention_mask"].to(dtype=torch.long)
        prompt_embeddings = self.llm_model.get_input_embeddings()(tokenized["input_ids"])

        if _debug_enabled() and not getattr(self, "_debug_printed", False):
            try:
                print(
                    f"[LLM-TSAD][debug] prompt_mode={mode} patch_mode={self.patch_mode} "
                    f"prompt_max_len={max_prompt_len} tokenized_len={tokenized['input_ids'].shape[1]} "
                    f"diag_prefix_len={int(getattr(self, 'diag_prefix_len', 0))} "
                    f"rag_prefix_len={int(getattr(self, 'rag_prefix_len', 0))} patch_nums={int(self.patch_nums)} "
                    f"llm_max_positions={int(self.llm_max_positions)} "
                    f"proto_topk={int(getattr(self.reprogramming_layer, 'proto_topk', 0))} "
                    f"proto_temp={float(getattr(self.reprogramming_layer, 'proto_temp', 1.0)):.3f} "
                    f"head_type={getattr(self, 'head_type', 'deterministic')}"
                )
            except Exception:
                pass
            self._debug_printed = True

        # patch embedding
        if self.patch_mode == "channel":
            x_var = x_norm.permute(0, 2, 1).contiguous()
            enc_out, _n_vars = self.patch_embedding(x_var)  # [(B*C), patch_nums, d_model]
            if prompt_embeddings.shape[0] != B * C:
                raise RuntimeError(f"Prompt batch mismatch (channel mode): {prompt_embeddings.shape[0]} vs {B*C}")
        else:
            enc_out = self.patch_embedding(x_norm)  # [B, patch_nums, d_model]
            if prompt_embeddings.shape[0] != B:
                raise RuntimeError(f"Prompt batch mismatch (multivar mode): {prompt_embeddings.shape[0]} vs {B}")

        # token prototypes (dtype-safe)
        word_embeddings = self.llm_model.get_input_embeddings().weight
        map_dtype = self.mapping_layer.weight.dtype
        if word_embeddings.dtype != map_dtype:
            word_embeddings = word_embeddings.to(dtype=map_dtype)
        source_embeddings = self.mapping_layer(word_embeddings.permute(1, 0)).permute(1, 0)

        if enc_out.dtype != map_dtype:
            enc_out = enc_out.to(dtype=map_dtype)
        if source_embeddings.dtype != map_dtype:
            source_embeddings = source_embeddings.to(dtype=map_dtype)
        enc_out = self.reprogramming_layer(enc_out, source_embeddings)

        # expose auxiliary losses (e.g., prototype routing regs) to the trainer
        self.last_aux_loss = getattr(self.reprogramming_layer, "last_aux_loss", None)

        # align embeds dtype for frozen LLM
        llm_dtype = self.llm_model.get_input_embeddings().weight.dtype
        if prompt_embeddings.dtype != llm_dtype:
            prompt_embeddings = prompt_embeddings.to(dtype=llm_dtype)
        if enc_out.dtype != llm_dtype:
            enc_out = enc_out.to(dtype=llm_dtype)

        # -------------------------- conditional prefixes --------------------------
        diag_prefix_embeddings: Optional[torch.Tensor] = None
        if int(getattr(self, "diag_prefix_len", 0)) > 0 and self.diag_mlp is not None and diag is not None:
            diag_vec = diag["diag_vec"].to(device=x_norm.device)
            if diag_vec.dtype != torch.float32:
                diag_vec = diag_vec.float()

            if self.patch_mode == "channel" and not bool(getattr(self, "diag_prefix_share", True)):
                # (ablation) do NOT share MLP computation across channels
                diag_vec_in = diag_vec.repeat_interleave(C, dim=0)
                prefix = self.diag_mlp(diag_vec_in)
                prefix = prefix.view(diag_vec_in.shape[0], int(self.diag_prefix_len), int(self.llm_hidden_size))
            else:
                prefix = self.diag_mlp(diag_vec)
                prefix = prefix.view(diag_vec.shape[0], int(self.diag_prefix_len), int(self.llm_hidden_size))
                if self.patch_mode == "channel":
                    prefix = prefix.repeat_interleave(C, dim=0)

            if self.diag_ln is not None:
                prefix = self.diag_ln(prefix)
            if self.diag_dropout is not None:
                prefix = self.diag_dropout(prefix)
            if prefix.dtype != llm_dtype:
                prefix = prefix.to(dtype=llm_dtype)
            diag_prefix_embeddings = prefix

        rag_prefix_embeddings = self._rag_soft_prefix_embeddings(x_norm)
        if rag_prefix_embeddings is not None and self.patch_mode == "channel":
            rag_prefix_embeddings = rag_prefix_embeddings.repeat_interleave(C, dim=0)

        llm_parts = [prompt_embeddings]
        mask_parts = [prompt_attn_mask]

        # order: text prompt -> diag soft-prefix -> rag soft-prefix -> patch tokens
        if diag_prefix_embeddings is not None:
            llm_parts.append(diag_prefix_embeddings)
            mask_parts.append(
                torch.ones(
                    (diag_prefix_embeddings.shape[0], diag_prefix_embeddings.shape[1]),
                    device=x_norm.device,
                    dtype=torch.long,
                )
            )

        if rag_prefix_embeddings is not None:
            if rag_prefix_embeddings.dtype != llm_dtype:
                rag_prefix_embeddings = rag_prefix_embeddings.to(dtype=llm_dtype)
            llm_parts.append(rag_prefix_embeddings)
            mask_parts.append(
                torch.ones(
                    (rag_prefix_embeddings.shape[0], rag_prefix_embeddings.shape[1]),
                    device=x_norm.device,
                    dtype=torch.long,
                )
            )
        llm_parts.append(enc_out)
        mask_parts.append(torch.ones((enc_out.shape[0], enc_out.shape[1]), device=x_norm.device, dtype=torch.long))

        llm_in = torch.cat(llm_parts, dim=1)
        llm_attn_mask = torch.cat(mask_parts, dim=1)
        if llm_in.shape[1] > self.llm_max_positions:
            llm_in = llm_in[:, -self.llm_max_positions :, :]
            llm_attn_mask = llm_attn_mask[:, -self.llm_max_positions :]

        llm_out = self.llm_model(
            inputs_embeds=llm_in,
            attention_mask=llm_attn_mask,
            use_cache=bool(getattr(self.cfg, "llm_use_cache", False)),
        ).last_hidden_state

        if self.llm_out_proj is not None:
            llm_out = self.llm_out_proj(llm_out)
        else:
            d_ff = int(self.cfg.d_ff)
            llm_out = llm_out[:, :, :d_ff]

        # -------------------------- output head --------------------------
        if self.patch_mode == "channel":
            llm_out = torch.reshape(llm_out, (-1, C, llm_out.shape[-2], llm_out.shape[-1]))
            llm_out = llm_out.permute(0, 1, 3, 2).contiguous()
            ts_out = llm_out[:, :, :, -self.patch_nums :]

            head_out = self.output_projection_channel(ts_out)
            if self.head_type == "gaussian":
                mu, log_var = head_out  # [B,C,pred_len]
                mu = mu.permute(0, 2, 1).contiguous()  # [B,pred_len,C]
                log_var = log_var.permute(0, 2, 1).contiguous()
            else:
                mu = head_out.permute(0, 2, 1).contiguous()  # [B,pred_len,C]
                log_var = None
        else:
            ts_hidden = llm_out.permute(0, 2, 1).contiguous()  # [B, d_ff, L]
            ts_out = ts_hidden[:, :, -self.patch_nums :]
            head_out = self.output_projection_multivar(ts_out)
            if self.head_type == "gaussian":
                mu, log_var = head_out  # [B,pred_len,C]
            else:
                mu = head_out
                log_var = None

        # denormalize mean
        mu = self.normalize_layer(mu, "denorm")
        if self.pred_act is not None:
            mu = self.pred_act(mu)

        # denormalize / clamp variance if gaussian
        if log_var is not None:
            # scale variance from normalized space -> real space using stored stdev
            stdev = getattr(self.normalize_layer, "_stdev", None)
            if stdev is None:
                raise RuntimeError("Gaussian head requested but Normalize._stdev is None (call norm before denorm)")
            eps = 1e-8
            log_var = log_var + 2.0 * torch.log(stdev + eps)
            # clamp to avoid numerical issues / trivial collapse
            min_log = math.log(max(self.sigma_min, 1e-8) ** 2)
            max_log = math.log(max(self.sigma_max, max(self.sigma_min, 1e-8)) ** 2)
            log_var = torch.clamp(log_var, min=min_log, max=max_log)
            return mu, log_var

        return mu
