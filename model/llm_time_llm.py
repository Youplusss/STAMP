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
from typing import List, Optional, Tuple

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
    """Align time-series token space to LLM embedding space via cross-attention."""

    def __init__(self, d_model: int, n_heads: int, d_keys: Optional[int] = None, d_llm: Optional[int] = None, attn_dropout: float = 0.1):
        super().__init__()
        d_keys = d_keys or (d_model // n_heads)
        d_llm = d_llm or d_model
        self.n_heads = int(n_heads)
        self.d_keys = int(d_keys)
        self.d_llm = int(d_llm)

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
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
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
    prompt_mode: str = "stats_short"  # none | dataset | stats | stats_short
    prompt_root: str = "expe/prompt_bank"
    dataset_name: str = "SWaT"
    prompt_domain: str = "anomaly_detection"
    top_k_lags: int = 5
    prompt_max_length: int = 512

    # RAG-PaP (optional)
    rag_mode: str = "none"  # none | knn | soft
    rag_memory_path: str = ""
    rag_topk: int = 3
    rag_max_items: int = 10000
    rag_seed: int = 42
    rag_prefix_len: int = 4
    rag_prefix_dropout: float = 0.0

    # output
    head_dropout: float = 0.0
    pred_activation: str = "none"  # none | sigmoid | tanh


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
        )

        patch_nums = int((cfg.seq_len - cfg.patch_len) / cfg.stride + 2)
        self.patch_nums = patch_nums
        head_nf = int(cfg.d_ff) * patch_nums

        if self.patch_mode == "channel":
            self.output_projection_channel = FlattenHead(
                nf=head_nf,
                target_window=cfg.pred_len,
                head_dropout=cfg.head_dropout,
            )
            self.output_projection_multivar = None
        else:
            self.output_projection_channel = None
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

            if proj is not None:
                self.rag_proj = proj.float()
                self.rag_L = int(L) if L is not None else None
            else:
                g = torch.Generator()
                g.manual_seed(int(cfg.rag_seed))
                L_use = min(cfg.seq_len, 32)
                self.rag_L = int(L_use)
                self.rag_proj = torch.randn((self.rag_L * cfg.enc_in, keys.shape[-1]), generator=g) / math.sqrt(self.rag_L * cfg.enc_in)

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

    # -------------------------- RAG helpers --------------------------

    def _rag_signature(self, x_norm: torch.Tensor) -> torch.Tensor:
        if self.rag_proj is None:
            raise RuntimeError("RAG enabled but rag_proj is None")
        B, T, C = x_norm.shape
        L = int(self.rag_L or min(T, 32))
        L = min(L, T)
        x_tail = x_norm[:, -L:, :]
        flat = x_tail.reshape(B, L * C)
        proj = self.rag_proj.to(x_norm.device)
        if proj.shape[0] != flat.shape[-1]:
            raise ValueError(
                f"RAG projection shape mismatch: proj_in={proj.shape[0]} vs flat={flat.shape[-1]}. "
                f"Rebuild memory with matching seq_len/enc_in."
            )
        return flat @ proj

    def _rag_reference_lines(self, x_norm: torch.Tensor) -> List[str]:
        if self.rag_keys is None:
            return [""] * x_norm.shape[0]
        B = x_norm.shape[0]
        sig = self._rag_signature(x_norm)
        sig = F.normalize(sig, dim=-1)
        keys = self.rag_keys.to(x_norm.device)
        sims = sig @ keys.t()
        k = max(1, int(self.rag_topk))
        _, idx = torch.topk(sims, k=min(k, sims.shape[-1]), dim=-1)
        if self.rag_stats is None:
            return ["Reference normal pattern: retrieved similar windows." for _ in range(B)]

        stats = self.rag_stats.to(x_norm.device)
        sel = stats[idx]
        agg = sel.mean(dim=1)
        lines: List[str] = []
        for b in range(B):
            s = agg[b]
            if s.numel() >= 5:
                lines.append(
                    f"Reference normal: mean≈{s[0].item():.3f}, std≈{s[1].item():.3f}, trend≈{s[2].item():.3f}, "
                    f"range≈[{s[3].item():.3f},{s[4].item():.3f}]."
                )
            else:
                lines.append(
                    f"Reference normal: mean≈{s[0].item():.3f}, std≈{s[1].item():.3f}, trend≈{s[2].item():.3f}."
                )
        return lines

    # -------------------------- prompt helpers --------------------------

    def _build_prompt_list_channel(self, x_norm: torch.Tensor) -> List[str]:
        """Build prompts for channel mode.

        Returns a list of length (B*C). Each (b,c) gets its own prompt.
        """
        mode = (getattr(self.cfg, "prompt_mode", "none") or "none").lower()
        B, _T, C = x_norm.shape
        if mode == "none":
            return ["" for _ in range(B * C)]

        min_values = x_norm.min(dim=1).values
        max_values = x_norm.max(dim=1).values
        med_values = x_norm.median(dim=1).values
        trend = x_norm.diff(dim=1).sum(dim=1)

        if mode in {"stats", "stats_short"} and int(getattr(self.cfg, "top_k_lags", 0)) > 0:
            lags: torch.Tensor = calcute_lags_fft(x_norm, top_k=int(getattr(self.cfg, "top_k_lags", 0)))
        else:
            lags = torch.zeros((B, 0), device=x.norm.device, dtype=torch.long)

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

    def _build_prompt_list_series(self, x_norm: torch.Tensor) -> List[str]:
        """Build prompts for multivariate tokenization.

        Returns a list of length B (one prompt per sample).
        """
        mode = (getattr(self.cfg, "prompt_mode", "none") or "none").lower()
        B, _T, _C = x_norm.shape
        if mode == "none":
            return ["" for _ in range(B)]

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
            lags = torch.zeros((B, 0), device=x.norm.device, dtype=torch.long)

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
        """Max prompt token length after reserving space for patch tokens and optional soft-RAG prefix."""
        reserved = int(self.patch_nums) + int(getattr(self, "rag_prefix_len", 0)) + 4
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

        if self.patch_mode == "channel":
            prompts = self._build_prompt_list_channel(x_norm)
        else:
            prompts = self._build_prompt_list_series(x_norm)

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

        # align embeds dtype for frozen LLM
        llm_dtype = self.llm_model.get_input_embeddings().weight.dtype
        if prompt_embeddings.dtype != llm_dtype:
            prompt_embeddings = prompt_embeddings.to(dtype=llm_dtype)
        if enc_out.dtype != llm_dtype:
            enc_out = enc_out.to(dtype=llm_dtype)

        prefix_embeddings = self._rag_soft_prefix_embeddings(x_norm)
        if prefix_embeddings is not None and self.patch_mode == "channel":
            prefix_embeddings = prefix_embeddings.repeat_interleave(C, dim=0)

        llm_parts = [prompt_embeddings]
        mask_parts = [prompt_attn_mask]
        if prefix_embeddings is not None:
            if prefix_embeddings.dtype != llm_dtype:
                prefix_embeddings = prefix_embeddings.to(dtype=llm_dtype)
            llm_parts.append(prefix_embeddings)
            mask_parts.append(torch.ones((prefix_embeddings.shape[0], prefix_embeddings.shape[1]), device=x_norm.device, dtype=torch.long))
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

        if self.patch_mode == "channel":
            llm_out = torch.reshape(llm_out, (-1, C, llm_out.shape[-2], llm_out.shape[-1]))
            llm_out = llm_out.permute(0, 1, 3, 2).contiguous()
            ts_out = llm_out[:, :, :, -self.patch_nums :]
            y = self.output_projection_channel(ts_out)
            y = y.permute(0, 2, 1).contiguous()
        else:
            ts_hidden = llm_out.permute(0, 2, 1).contiguous()  # [B, d_ff, L]
            ts_out = ts_hidden[:, :, -self.patch_nums :]
            y = self.output_projection_multivar(ts_out)

        y = self.normalize_layer(y, "denorm")

        if self.pred_act is not None:
            y = self.pred_act(y)

        return y
