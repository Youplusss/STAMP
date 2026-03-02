# -*- coding: utf-8 -*-
"""Branch-only training entrypoint.

This script is meant for *decoupled* experiments where you only train ONE branch:
- llm predictor
- mamba predictor
- mamba recon

It reuses the same dataloaders and model builders as the main `run.py`.

Note
----
For convenience, we keep a set of sane *fixed defaults* inside the script for
common hyper-parameters (window_size/n_pred/downsample/MAS/LRs, etc.).
This makes CLI commands shorter. You can still override them via CLI if needed.
"""

from __future__ import annotations

import argparse
import os
import sys

# Ensure repo root is on sys.path when running as a script:
#   python branch/run.py ...
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import torch

from lib.metrics import build_pred_loss, masked_mse_loss
from lib.paths import resolve_experiment_dirs
from lib.utils import plot_history_pred
from model.utils import init_seed, print_model_parameters


# ---- fixed defaults (keep commands short) ----
_FIXED_DEFAULTS = {
    # sequence
    "window_size": 15,
    "n_pred": 3,
    "in_channels": 1,
    "out_channels": 1,
    # data
    "val_ratio": 0.2,
    "is_down_sample": True,
    "down_len": 100,
    "is_mas": True,
    "real_value": False,
    # training
    "seed": 666,
    "epochs": 30,
    "batch_size": 4,
    "pred_lr_init": 1e-3,
    "ae_lr_init": 1e-3,
    "pred_weight_decay": 1e-4,
    "ae_weight_decay": 1e-4,
    "early_stop": True,
    "early_stop_patience": 10,
    "grad_clip": True,
    "max_grad_norm": 1.0,
    # mamba
    "mamba_use_mas": True,
    "mamba_d_model": 256,
    "mamba_e_layers": 3,
    "mamba_d_state": 16,
    "mamba_d_conv": 4,
    "mamba_expand": 2,
    "mamba_dropout": 0.1,
    "mamba_use_norm": True,
    "mamba_use_last_residual": True,
    # recon
    "recon_d_model": 256,
    "recon_num_layers": "2,2,2",
    "recon_d_state": 16,
    "recon_d_conv": 4,
    "recon_expand": 2,
    "recon_dropout": 0.1,
    "recon_output_activation": "auto",
    # llm
    "llm_backend": "gpt2",
    "llm_pretrained": True,
    "llm_layers": 6,
    "llm_dtype": "auto",
    "llm_grad_ckpt": False,
    "llm_load_in_4bit": False,
    "llm_load_in_8bit": False,
    "llm_use_cache": False,
    "llm_use_mas": False,
    "llm_patch_len": 4,
    "llm_stride": 2,
    "llm_patch_mode": "channel",
    "llm_prompt_max_length": 512,
    "llm_rag_mode": "none",
    "llm_rag_memory": "",
    "llm_rag_topk": 3,
    "llm_rag_max_items": 10000,
    "llm_rag_seed": 42,
    # new (patched llm_time_llm)
    "llm_use_output_proj": True,
    "llm_out_proj_dropout": 0.0,
    "llm_rag_prefix_len": 4,
    "llm_rag_prefix_dropout": 0.0,
    "llm_rag_key_type": "rp",
    "llm_rag_topm": 8,
    "llm_rag_topm_score": "diff",
    "llm_rag_var_embed_dim": 8,
    "llm_rag_topm_include_indices": True,
    "llm_rag_knn_format": "numeric",
    "llm_rag_knn_use_gate": False,
    "llm_rag_knn_sim_th": 0.2,
    "llm_rag_bucket_zth": 0.5,
    "llm_rag_gate_mode": "none",
    "llm_rag_gate_conf_th": 0.0,
    "llm_rag_gate_conf_tau": 0.1,
    "llm_rag_gate_incon_th": 1.0,
    "llm_rag_gate_incon_tau": 0.5,
    "llm_rag_gate_suspect_th": 2.5,
    "llm_rag_gate_suspect_tau": 0.5,
    "llm_rag_gate_min": 0.0,
    "llm_rag_gate_max": 1.0,
    "llm_d_model": 32,
    "llm_d_ff": 32,
    "llm_n_heads": 4,
    "llm_dropout": 0.1,
    "llm_head_dropout": 0.0,
    "llm_pred_activation": "none",

    # ---- v2: reprogramming prototype routing ----
    "llm_proto_topk": 0,
    "llm_proto_temp": 1.0,
    "llm_proto_dropout": 0.0,
    "llm_proto_entropy_weight": 0.0,
    "llm_proto_usage_weight": 0.0,
    "llm_proto_diversity_weight": 0.0,

    # ---- v2: uncertainty head ----
    "llm_head_type": "deterministic",  # deterministic | gaussian
    "llm_sigma_min": 1e-3,
    "llm_sigma_max": 10.0,

    # ---- v2: aux loss global weight (e.g., prototype regs) ----
    "llm_aux_loss_weight": 1.0,
    "llm_prompt_mode": "stats_short",
    "llm_prompt_root": "expe/prompt_bank",
    "llm_prompt_domain": "anomaly_detection",
    "llm_top_k_lags": 5,
    "llm_feature_mixer": "none",
    "llm_mixer_rank": 64,

    # ---- TSAD-PaP++ (diag prompt + conditional soft-prefix) ----
    "llm_diag_top_m": 3,
    "llm_diag_prefix_len": 0,
    "llm_diag_prefix_dropout": 0.0,
    "llm_diag_prefix_share": True,
    "llm_diag_enable_corr": False,
    "llm_diag_corr_top_pairs": 2,
    "llm_diag_enable_ms": True,
    "llm_diag_ms_short_window": 3,
    "llm_diag_ms_long_window": 7,
    "llm_diag_ms_spike_thr": 1.5,
    "llm_diag_jump_z": 3.0,
    "llm_diag_drift_z": 1.5,
    "llm_diag_stuck_ratio": 0.8,
    "llm_diag_w_dev": 1.0,
    "llm_diag_w_change": 1.0,
    "llm_diag_w_trend": 0.5,
    "llm_diag_w_stuck": 0.5,

    # ---- Eval-align loss (TopK×Horizon) ----
    "pred_loss_type": "mse",  # mse | nll | topk_mse | topk_nll | topk_mae | topk_huber | mix | mix_nll
    "pred_topk": 1,
    "pred_horizon_agg": "max",
    "pred_feature_agg": "sum",
    "pred_mix_alpha": 0.3,
    "pred_mix_topk_base": "mse",  # mse | mae | huber | nll
    "pred_huber_delta": 1.0,
}


def _apply_fixed_defaults(args):
    """Apply internal defaults if a field is missing.

    We intentionally don't override user-provided CLI values.
    """

    for k, v in _FIXED_DEFAULTS.items():
        if not hasattr(args, k):
            setattr(args, k, v)


def get_default_device():
    return torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")


def to_device(data, device):
    if isinstance(data, (list, tuple)):
        return [to_device(x, device) for x in data]
    return data.to(device, non_blocking=True)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="LLM-TSAD branch-only training")

    # ---- core ----
    p.add_argument("--data", type=str, default="SWaT")
    p.add_argument("--group", default=None, type=str)
    p.add_argument("--gpu_id", default="0", type=str)
    p.add_argument("--log_dir", default="expe_branch", type=str)
    p.add_argument("--debug", default=False, type=eval)
    p.add_argument(
        "--debug_align",
        default=False,
        type=eval,
        help="(v2) print an alignment checklist & one-time prompt/prefix debug logs",
    )

    # select branch
    p.add_argument(
        "--branch",
        type=str,
        required=True,
        choices=["llm_pred", "mamba_pred", "mamba_recon"],
        help="which single branch to train",
    )

    # -------------------------------
    # Short aliases (optional) to keep commands short
    # -------------------------------
    # These simply map to existing args. Use them if you want a shorter CLI.
    p.add_argument("-d", "--dataset", dest="data", help="alias of --data")
    p.add_argument("-g", "--gpu", dest="gpu_id", help="alias of --gpu_id")
    p.add_argument("-o", "--out", dest="log_dir", help="alias of --log_dir")
    p.add_argument("-e", dest="epochs", type=int, help="alias of --epochs")
    p.add_argument("-b", dest="batch_size", type=int, help="alias of --batch_size")

    # dataset optional overrides
    p.add_argument("--train_file", default=None, type=str)
    p.add_argument("--test_file", default=None, type=str)

    # Data/downsample knobs (kept optional; defaults match internal fixed defaults)
    p.add_argument("--val_ratio", type=float, default=_FIXED_DEFAULTS["val_ratio"])
    p.add_argument("--is_down_sample", default=_FIXED_DEFAULTS["is_down_sample"], type=eval)
    p.add_argument("--down_len", type=int, default=_FIXED_DEFAULTS["down_len"], help="downsample length (default: 100)")

    # shapes (mostly inferred from data; keep nnodes override)
    p.add_argument("--nnodes", type=int, default=45)

    # training
    p.add_argument("--epochs", type=int, default=_FIXED_DEFAULTS["epochs"])
    p.add_argument("--batch_size", type=int, default=_FIXED_DEFAULTS["batch_size"])

    # predictor loss (Eval-align)
    p.add_argument(
        "--pred_loss_type",
        type=str,
        default=_FIXED_DEFAULTS["pred_loss_type"],
        choices=["mse", "nll", "topk_mse", "topk_nll", "topk_mae", "topk_huber", "mix", "mix_nll"],
        help="predictor training loss (Eval-align TopK×Horizon)",
    )
    p.add_argument("--pred_topk", type=int, default=_FIXED_DEFAULTS["pred_topk"], help="top-k features for topk_* losses")
    p.add_argument(
        "--pred_horizon_agg",
        type=str,
        default=_FIXED_DEFAULTS["pred_horizon_agg"],
        choices=["sum", "mean", "max"],
        help="horizon aggregation inside topk_* losses",
    )
    p.add_argument(
        "--pred_feature_agg",
        type=str,
        default=_FIXED_DEFAULTS["pred_feature_agg"],
        choices=["sum", "mean", "max"],
        help="aggregation over selected top-k features inside topk_* losses",
    )
    p.add_argument("--pred_mix_alpha", type=float, default=_FIXED_DEFAULTS["pred_mix_alpha"], help="alpha for mix loss")
    p.add_argument(
        "--pred_mix_topk_base",
        type=str,
        default=_FIXED_DEFAULTS["pred_mix_topk_base"],
        choices=["mse", "mae", "huber", "nll"],
        help="base loss for the TopK component in mix mode",
    )
    p.add_argument("--pred_huber_delta", type=float, default=_FIXED_DEFAULTS["pred_huber_delta"], help="delta for huber losses")

    # lighter-weight overrides when you need them
    p.add_argument("--seed", type=int, default=_FIXED_DEFAULTS["seed"])
    p.add_argument("--pred_lr_init", type=float, default=_FIXED_DEFAULTS["pred_lr_init"])
    p.add_argument("--ae_lr_init", type=float, default=_FIXED_DEFAULTS["ae_lr_init"])

    # ---- LLM predictor (only used when branch=llm_pred) ----
    p.add_argument("--llm_model", type=str, default="gpt2", help="HF repo id or local snapshot path")
    p.add_argument("--llm_backend", type=str, default=_FIXED_DEFAULTS["llm_backend"], help="gpt2 | bert | llama (AutoModel)")
    p.add_argument("--hf_cache_dir", type=str, default=None)
    p.add_argument("--hf_local_files_only", default=False, type=eval)
    p.add_argument("--llm_layers", type=int, default=_FIXED_DEFAULTS["llm_layers"])
    p.add_argument(
        "--llm_dtype",
        type=str,
        default=_FIXED_DEFAULTS["llm_dtype"],
        choices=["auto", "float16", "bfloat16", "float32"],
    )
    p.add_argument("--llm_grad_ckpt", default=_FIXED_DEFAULTS["llm_grad_ckpt"], type=eval)
    p.add_argument("--llm_use_cache", default=_FIXED_DEFAULTS["llm_use_cache"], type=eval)

    # new: patch/prompt/RAG knobs
    p.add_argument("--llm_patch_len", type=int, default=_FIXED_DEFAULTS["llm_patch_len"], help="time patch length")
    p.add_argument("--llm_stride", type=int, default=_FIXED_DEFAULTS["llm_stride"], help="patch stride")
    p.add_argument("--llm_patch_mode", type=str, default=_FIXED_DEFAULTS["llm_patch_mode"], choices=["channel", "multivar", "multivar_v2"])

    # new: model capacity / regularization knobs
    p.add_argument("--llm_d_model", type=int, default=_FIXED_DEFAULTS["llm_d_model"], help="patch token embedding dim")
    p.add_argument("--llm_d_ff", type=int, default=_FIXED_DEFAULTS["llm_d_ff"], help="LLM-side hidden used by TS head")
    p.add_argument("--llm_n_heads", type=int, default=_FIXED_DEFAULTS["llm_n_heads"], help="reprogramming attention heads")
    p.add_argument("--llm_dropout", type=float, default=_FIXED_DEFAULTS["llm_dropout"], help="dropout inside TS modules")
    p.add_argument("--llm_head_dropout", type=float, default=_FIXED_DEFAULTS["llm_head_dropout"], help="dropout for output head")
    p.add_argument("--llm_pred_activation", type=str, default=_FIXED_DEFAULTS["llm_pred_activation"], choices=["none", "sigmoid", "tanh"], help="optional activation after denorm")

    # (patched llm_time_llm) LLM output projection controls
    p.add_argument(
        "--llm_use_output_proj",
        default=_FIXED_DEFAULTS["llm_use_output_proj"],
        type=eval,
        help="use an output projection (LLM hidden -> d_ff) before the TSAD head",
    )
    p.add_argument(
        "--llm_out_proj_dropout",
        type=float,
        default=_FIXED_DEFAULTS["llm_out_proj_dropout"],
        help="dropout used inside the output projection",
    )

    # ---- v2: reprogramming prototype routing (Time-LLM core) ----
    p.add_argument("--llm_proto_topk", type=int, default=_FIXED_DEFAULTS["llm_proto_topk"], help="(v2) top-k prototypes per token/head (0 disables)")
    p.add_argument("--llm_proto_temp", type=float, default=_FIXED_DEFAULTS["llm_proto_temp"], help="(v2) prototype attention temperature")
    p.add_argument("--llm_proto_dropout", type=float, default=_FIXED_DEFAULTS["llm_proto_dropout"], help="(v2) prototype dropout before softmax")
    p.add_argument("--llm_proto_entropy_weight", type=float, default=_FIXED_DEFAULTS["llm_proto_entropy_weight"], help="(v2) entropy penalty weight")
    p.add_argument("--llm_proto_usage_weight", type=float, default=_FIXED_DEFAULTS["llm_proto_usage_weight"], help="(v2) usage KL-to-uniform weight")
    p.add_argument("--llm_proto_diversity_weight", type=float, default=_FIXED_DEFAULTS["llm_proto_diversity_weight"], help="(v2) prototype diversity weight")

    # ---- v2: uncertainty-aware output head ----
    p.add_argument(
        "--llm_head_type",
        type=str,
        default=_FIXED_DEFAULTS["llm_head_type"],
        choices=["deterministic", "gaussian"],
        help="(v2) output head type",
    )
    p.add_argument("--llm_sigma_min", type=float, default=_FIXED_DEFAULTS["llm_sigma_min"], help="(v2) min sigma clamp (real scale)")
    p.add_argument("--llm_sigma_max", type=float, default=_FIXED_DEFAULTS["llm_sigma_max"], help="(v2) max sigma clamp (real scale)")

    # ---- v2: global weight for model-provided aux_loss ----
    p.add_argument("--llm_aux_loss_weight", type=float, default=_FIXED_DEFAULTS["llm_aux_loss_weight"], help="(v2) multiplier for pred_model.aux_loss")

    # new: prompt knobs
    p.add_argument(
        "--llm_prompt_mode",
        type=str,
        default=_FIXED_DEFAULTS["llm_prompt_mode"],
        choices=["none", "dataset", "stats", "stats_short", "tsad_short", "tsad", "tsad_hybrid"],
    )
    p.add_argument("--llm_prompt_root", type=str, default=_FIXED_DEFAULTS["llm_prompt_root"], help="prompt bank directory")
    p.add_argument("--llm_prompt_domain", type=str, default=_FIXED_DEFAULTS["llm_prompt_domain"], help="task domain tag")
    p.add_argument("--llm_top_k_lags", type=int, default=_FIXED_DEFAULTS["llm_top_k_lags"], help="(stats prompt) top-k lags")
    p.add_argument("--llm_prompt_max_length", type=int, default=_FIXED_DEFAULTS["llm_prompt_max_length"], help="max prompt tokens (will be clamped by LLM context)")

    # TSAD-PaP++ knobs
    p.add_argument("--llm_diag_top_m", type=int, default=_FIXED_DEFAULTS["llm_diag_top_m"], help="top-M suspect variables per window")
    p.add_argument("--llm_diag_prefix_len", type=int, default=_FIXED_DEFAULTS["llm_diag_prefix_len"], help="diag soft-prefix token length (0 disables)")
    p.add_argument("--llm_diag_prefix_dropout", type=float, default=_FIXED_DEFAULTS["llm_diag_prefix_dropout"], help="dropout on diag soft-prefix")
    p.add_argument("--llm_diag_prefix_share", default=_FIXED_DEFAULTS["llm_diag_prefix_share"], type=eval, help="share diag prefix across channels in patch_mode=channel")
    p.add_argument("--llm_diag_enable_corr", default=_FIXED_DEFAULTS["llm_diag_enable_corr"], type=eval, help="add correlation-break hints (text + vector)")
    p.add_argument("--llm_diag_corr_top_pairs", type=int, default=_FIXED_DEFAULTS["llm_diag_corr_top_pairs"], help="how many corr-break pairs to show")
    p.add_argument("--llm_diag_enable_ms", default=_FIXED_DEFAULTS["llm_diag_enable_ms"], type=eval, help="add multi-scale hints (spike-like vs drift-like)")
    p.add_argument("--llm_diag_ms_short_window", type=int, default=_FIXED_DEFAULTS["llm_diag_ms_short_window"], help="short MA window for multi-scale")
    p.add_argument("--llm_diag_ms_long_window", type=int, default=_FIXED_DEFAULTS["llm_diag_ms_long_window"], help="long MA window for multi-scale")
    p.add_argument("--llm_diag_ms_spike_thr", type=float, default=_FIXED_DEFAULTS["llm_diag_ms_spike_thr"], help="ratio threshold for spike-like")
    p.add_argument("--llm_diag_jump_z", type=float, default=_FIXED_DEFAULTS["llm_diag_jump_z"], help="z threshold for jump type")
    p.add_argument("--llm_diag_drift_z", type=float, default=_FIXED_DEFAULTS["llm_diag_drift_z"], help="z threshold for drift type")
    p.add_argument("--llm_diag_stuck_ratio", type=float, default=_FIXED_DEFAULTS["llm_diag_stuck_ratio"], help="ratio threshold for stuck type")
    p.add_argument("--llm_diag_w_dev", type=float, default=_FIXED_DEFAULTS["llm_diag_w_dev"], help="weight for deviation score")
    p.add_argument("--llm_diag_w_change", type=float, default=_FIXED_DEFAULTS["llm_diag_w_change"], help="weight for change score")
    p.add_argument("--llm_diag_w_trend", type=float, default=_FIXED_DEFAULTS["llm_diag_w_trend"], help="weight for trend score")
    p.add_argument("--llm_diag_w_stuck", type=float, default=_FIXED_DEFAULTS["llm_diag_w_stuck"], help="weight for stuck score")

    # RAG-PaP knobs (optional)
    p.add_argument("--llm_rag_mode", type=str, default=_FIXED_DEFAULTS["llm_rag_mode"], choices=["none", "knn", "soft"], help="RAG mode")
    p.add_argument("--llm_rag_memory", type=str, default=_FIXED_DEFAULTS["llm_rag_memory"], help="path to RAG memory (.pth)")
    p.add_argument("--llm_rag_topk", type=int, default=_FIXED_DEFAULTS["llm_rag_topk"], help="RAG top-k")
    p.add_argument("--llm_rag_max_items", type=int, default=_FIXED_DEFAULTS["llm_rag_max_items"], help="cap memory items")
    p.add_argument("--llm_rag_seed", type=int, default=_FIXED_DEFAULTS["llm_rag_seed"], help="seed (used only if memory file has no projection)")
    p.add_argument("--llm_rag_prefix_len", type=int, default=_FIXED_DEFAULTS["llm_rag_prefix_len"], help="soft-RAG prefix length")
    p.add_argument("--llm_rag_prefix_dropout", type=float, default=_FIXED_DEFAULTS["llm_rag_prefix_dropout"], help="dropout on soft prefix")

    # new: retrieval key variants (ablation)
    p.add_argument("--llm_rag_key_type", type=str, default=_FIXED_DEFAULTS["llm_rag_key_type"], choices=["rp", "topm"])
    p.add_argument("--llm_rag_topm", type=int, default=_FIXED_DEFAULTS["llm_rag_topm"], help="(topm key) number of variables to keep")
    p.add_argument("--llm_rag_topm_score", type=str, default=_FIXED_DEFAULTS["llm_rag_topm_score"], choices=["diff", "zmax", "var"])
    p.add_argument("--llm_rag_var_embed_dim", type=int, default=_FIXED_DEFAULTS["llm_rag_var_embed_dim"], help="(topm key) variable-id embedding dim")
    p.add_argument("--llm_rag_topm_include_indices", default=_FIXED_DEFAULTS["llm_rag_topm_include_indices"], type=eval)

    # new: kNN-RAG text formatting (ablation)
    p.add_argument("--llm_rag_knn_format", type=str, default=_FIXED_DEFAULTS["llm_rag_knn_format"], choices=["numeric", "bucket"])
    p.add_argument("--llm_rag_knn_use_gate", default=_FIXED_DEFAULTS["llm_rag_knn_use_gate"], type=eval, help="skip kNN reference when sim below threshold")
    p.add_argument("--llm_rag_knn_sim_th", type=float, default=_FIXED_DEFAULTS["llm_rag_knn_sim_th"], help="kNN gate threshold on top1 sim")
    p.add_argument("--llm_rag_bucket_zth", type=float, default=_FIXED_DEFAULTS["llm_rag_bucket_zth"], help="bucket threshold on z-normalized stats")

    # new: soft-RAG confidence gating (ablation)
    p.add_argument(
        "--llm_rag_gate_mode",
        type=str,
        default=_FIXED_DEFAULTS["llm_rag_gate_mode"],
        choices=["none", "margin", "top1", "incon", "margin_incon", "top1_incon"],
        help="per-sample gate for soft-RAG prefix (fix precision↑ recall↓)",
    )
    p.add_argument("--llm_rag_gate_conf_th", type=float, default=_FIXED_DEFAULTS["llm_rag_gate_conf_th"])
    p.add_argument("--llm_rag_gate_conf_tau", type=float, default=_FIXED_DEFAULTS["llm_rag_gate_conf_tau"])
    p.add_argument("--llm_rag_gate_incon_th", type=float, default=_FIXED_DEFAULTS["llm_rag_gate_incon_th"])
    p.add_argument("--llm_rag_gate_incon_tau", type=float, default=_FIXED_DEFAULTS["llm_rag_gate_incon_tau"])
    p.add_argument("--llm_rag_gate_suspect_th", type=float, default=_FIXED_DEFAULTS["llm_rag_gate_suspect_th"])
    p.add_argument("--llm_rag_gate_suspect_tau", type=float, default=_FIXED_DEFAULTS["llm_rag_gate_suspect_tau"])
    p.add_argument("--llm_rag_gate_min", type=float, default=_FIXED_DEFAULTS["llm_rag_gate_min"])
    p.add_argument("--llm_rag_gate_max", type=float, default=_FIXED_DEFAULTS["llm_rag_gate_max"])

    # new: feature mixer (optional)
    p.add_argument("--llm_feature_mixer", type=str, default=_FIXED_DEFAULTS["llm_feature_mixer"], choices=["none", "identity", "mlp", "lowrank", "mix"], help="optional cross-feature mixer")
    p.add_argument("--llm_mixer_rank", type=int, default=_FIXED_DEFAULTS["llm_mixer_rank"], help="mixer bottleneck rank")

    return p


def load_dataloaders(args, device):
    # reuse the same implementation from main test.py (also used in main run.py)
    import importlib

    main_test = importlib.import_module("test")
    return main_test.load_dataloaders(args, device)


def infer_and_override_data_shape(args, train_loader):
    import importlib

    main_run = importlib.import_module("run")
    return main_run.infer_and_override_data_shape(args, train_loader)


def _resolve_hf_snapshot(model_ref: str, cache_root: str | None) -> str | None:
    """Try to resolve a short model name or repo id to a local HF snapshot path.

    Supports common HF cache layouts:
      - <cache_root>/models--ORG--NAME/snapshots/<hash>
      - <cache_root>/hub/models--ORG--NAME/snapshots/<hash>

    Returns a snapshot directory path if found, else None.
    """

    if not model_ref:
        return None

    # if user already passed a local directory, keep it
    if os.path.isdir(model_ref):
        return model_ref

    # candidate cache roots (user-provided > env > common defaults)
    roots: list[str] = []
    if cache_root:
        roots.append(cache_root)
    for env_k in ("HF_HOME", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
        v = os.environ.get(env_k)
        if v:
            roots.append(v)

    # common linux locations
    roots.extend([
        os.path.expanduser("~/.cache/huggingface"),
        os.path.expanduser("~/code/huggingface"),
    ])

    # build model dir name patterns
    # - if user said "gpt2", try models--gpt2 and models--openai-community--gpt2
    # - if user said "openai-community/gpt2", map to models--openai-community--gpt2
    model_ref = model_ref.strip()
    if "/" in model_ref:
        org, name = model_ref.split("/", 1)
        candidates = [f"models--{org}--{name}"]
    else:
        candidates = [
            f"models--{model_ref}",
            f"models--openai-community--{model_ref}",
        ]

    for root in roots:
        for base in (root, os.path.join(root, "hub")):
            for cand in candidates:
                snap_root = os.path.join(base, cand, "snapshots")
                if not os.path.isdir(snap_root):
                    continue
                # pick the newest snapshot dir
                try:
                    snaps = [
                        os.path.join(snap_root, d)
                        for d in os.listdir(snap_root)
                        if os.path.isdir(os.path.join(snap_root, d))
                    ]
                except OSError:
                    continue
                if not snaps:
                    continue
                snaps.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                return snaps[0]

    return None


def _canonicalize_llm_model_args(args):
    """Make --llm_model accept short names while preferring local snapshots.

    Behavior:
      - If `--llm_model` points to an existing local directory, we use it and force offline (local_files_only=True).
      - Otherwise, we try to resolve a local HF snapshot under common cache roots.
        If we find one, we use that snapshot path and force offline.
      - If no local snapshot is found, we keep the original repo id and DO NOT force offline,
        so Transformers can download from Hub/mirror when needed.

    Also: auto-pick llm_backend for common model families.
      - GPT2-like: llm_backend='gpt2'
      - Qwen/Llama-like decoder-only: llm_backend='llama' (AutoModel)
    """

    if str(getattr(args, "branch", "")).lower() != "llm_pred":
        return

    cache_root = getattr(args, "hf_cache_dir", None)
    raw_ref = str(getattr(args, "llm_model", "")).strip()

    # If user already passed a local directory, keep it and force offline.
    if raw_ref and os.path.isdir(raw_ref):
        args.llm_model = raw_ref
        args.hf_local_files_only = True
    else:
        resolved = _resolve_hf_snapshot(raw_ref, cache_root)
        if resolved:
            args.llm_model = resolved
            args.hf_local_files_only = True

    # backend auto-detect (can still be overridden by CLI)
    if not hasattr(args, "llm_backend") or args.llm_backend is None:
        args.llm_backend = _FIXED_DEFAULTS.get("llm_backend", "gpt2")

    ref = (raw_ref or "").lower()
    if "qwen" in ref:
        args.llm_backend = "llama"
    # if a local snapshot path contains qwen in folder name
    if isinstance(getattr(args, "llm_model", None), str) and "qwen" in str(args.llm_model).lower():
        args.llm_backend = "llama"


def _print_alignment_check(args, stage: str = "train"):
    """Print a compact alignment checklist (<=10 items).

    This is meant to help you verify that *baseline* and *new variants* are truly
    comparable (seed, shapes, prompt/prefix lengths, loss/score settings, etc.).
    """

    items = {
        "stage": stage,
        "data": getattr(args, "data", None),
        "seed": getattr(args, "seed", None),
        "window_size": getattr(args, "window_size", None),
        "n_pred": getattr(args, "n_pred", None),
        "down_len": getattr(args, "down_len", None),
        "pred_loss": getattr(args, "pred_loss_type", None),
        "pred_topk": getattr(args, "pred_topk", None),
        "horizon_agg": getattr(args, "pred_horizon_agg", None),
        "feature_agg": getattr(args, "pred_feature_agg", None),
        "llm_model": getattr(args, "llm_model", None),
        "llm_backend": getattr(args, "llm_backend", None),
        "llm_layers": getattr(args, "llm_layers", None),
        "patch_mode": getattr(args, "llm_patch_mode", None),
        "patch_len": getattr(args, "llm_patch_len", None),
        "stride": getattr(args, "llm_stride", None),
        "prompt_mode": getattr(args, "llm_prompt_mode", None),
        "prompt_max_len": getattr(args, "llm_prompt_max_length", None),
        "diag_prefix_len": getattr(args, "llm_diag_prefix_len", None),
        "rag_mode": getattr(args, "llm_rag_mode", None),
        "proto_topk": getattr(args, "llm_proto_topk", None),
        "proto_temp": getattr(args, "llm_proto_temp", None),
        "head_type": getattr(args, "llm_head_type", None),
    }

    keys = [
        "stage",
        "data",
        "seed",
        "window_size",
        "n_pred",
        "down_len",
        "pred_loss",
        "pred_topk",
        "horizon_agg",
        "feature_agg",
        "llm_model",
        "llm_backend",
        "llm_layers",
        "patch_mode",
        "patch_len",
        "stride",
        "prompt_mode",
        "prompt_max_len",
        "diag_prefix_len",
        "rag_mode",
        "proto_topk",
        "proto_temp",
        "head_type",
    ]

    print("\n[ALIGN-CHECK] Key settings")
    for k in keys:
        print(f"  - {k}: {items.get(k)}")
    print(
        "  - note: prompt/prefix actual lengths + llm_max_positions + masks are printed by model when --debug_align=True\n"
    )


def main():
    args = build_arg_parser().parse_args()
    _apply_fixed_defaults(args)
    _canonicalize_llm_model_args(args)

    if bool(getattr(args, "debug_align", False)):
        # one-time model-side prompt/prefix debugging
        os.environ["LLM_TSAD_DEBUG_PROMPT"] = "1"
        _print_alignment_check(args, stage="train")

    # make a readable model name
    args.model = f"branch_{args.branch}"

    # CUDA device selection:
    # - If user already set CUDA_VISIBLE_DEVICES in the shell (recommended for multi-process/nohup),
    #   DO NOT override it here.
    # - Otherwise, allow --gpu_id to set CUDA_VISIBLE_DEVICES.
    #   Note: when CUDA_VISIBLE_DEVICES is set to a single GPU (e.g. "3"), inside the process
    #   it becomes cuda:0. This is why OOM messages may mention "GPU 0" while actually using the
    #   first (and only) visible device.
    if "CUDA_VISIBLE_DEVICES" not in os.environ or os.environ.get("CUDA_VISIBLE_DEVICES", "") == "":
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
        print(f"[Device] Set CUDA_VISIBLE_DEVICES={os.environ['CUDA_VISIBLE_DEVICES']} (from --gpu_id)")
    else:
        print(f"[Device] Using existing CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}")

    exp = resolve_experiment_dirs(args.log_dir)
    args.run_id = exp.run_id
    args.log_dir = exp.root
    args.log_dir_log = exp.log_dir
    args.log_dir_pth = exp.pth_dir
    args.log_dir_pdf = exp.pdf_dir

    device = get_default_device()
    args.device = device

    init_seed(args.seed)

    train_loader, val_loader, test_loader, _y_test_labels, scaler = load_dataloaders(args, device)
    infer_and_override_data_shape(args, train_loader)

    os.makedirs(exp.log_dir, exist_ok=True)
    os.makedirs(exp.pth_dir, exist_ok=True)
    os.makedirs(exp.pdf_dir, exist_ok=True)

    branch = args.branch.lower()

    if branch in ("llm_pred", "mamba_pred"):
        # build predictor
        if branch == "llm_pred":
            from model.llm_wrappers import build_stamp_llm_predictor

            pred_model = build_stamp_llm_predictor(args)
        else:
            from model.mamba_wrappers import build_stamp_mamba_models

            mamba_pred, _mamba_ae = build_stamp_mamba_models(args)
            pred_model = mamba_pred

        pred_model = to_device(pred_model, device)

        pred_params = list(pred_model.parameters())
        if len(pred_params) == 0:
            raise ValueError("Predictor has no trainable parameters")

        pred_opt = torch.optim.Adam(pred_params, lr=args.pred_lr_init, eps=1e-8, weight_decay=float(args.pred_weight_decay))
        loss_fn = build_pred_loss(
            pred_loss_type=str(getattr(args, 'pred_loss_type', 'mse')),
            mask_value=-0.01,
            topk=int(getattr(args, 'pred_topk', 1)),
            horizon_agg=str(getattr(args, 'pred_horizon_agg', 'max')),
            feature_agg=str(getattr(args, 'pred_feature_agg', 'sum')),
            huber_delta=float(getattr(args, 'pred_huber_delta', 1.0)),
            mix_alpha=float(getattr(args, 'pred_mix_alpha', 0.3)),
            mix_topk_base=str(getattr(args, 'pred_mix_topk_base', 'mse')),
        )

        print_model_parameters(pred_model)

        from branch.trainer import PredOnlyTrainer
        from lib.logger import get_logger

        logger = get_logger(exp.log_dir, name=args.model, debug=args.debug, data=args.data, tag="train", model=args.model, run_id=exp.run_id, console=True)
        trainer = PredOnlyTrainer(pred_model, loss_fn, pred_opt, train_loader, val_loader, test_loader, args, scaler, logger=logger)
        history = trainer.train()
        plot_history_pred(history, model=args.model, data=args.data, out_dir=exp.pdf_dir, show=False)

    elif branch == "mamba_recon":
        from model.mamba_wrappers import build_stamp_mamba_models

        _mamba_pred, ae_model = build_stamp_mamba_models(args)
        ae_model = to_device(ae_model, device)

        ae_params = list(ae_model.parameters())
        if len(ae_params) == 0:
            raise ValueError("Recon model has no trainable parameters")

        ae_opt = torch.optim.Adam(ae_params, lr=args.ae_lr_init, eps=1e-8, weight_decay=float(args.ae_weight_decay))
        loss_fn = masked_mse_loss(mask_value=-0.01)

        print_model_parameters(ae_model)

        from branch.trainer import ReconOnlyTrainer
        from lib.logger import get_logger

        logger = get_logger(exp.log_dir, name=args.model, debug=args.debug, data=args.data, tag="train", model=args.model, run_id=exp.run_id, console=True)
        trainer = ReconOnlyTrainer(ae_model, loss_fn, ae_opt, train_loader, val_loader, test_loader, args, scaler, logger=logger)
        history = trainer.train()
        plot_history_pred(history, model=args.model, data=args.data, out_dir=exp.pdf_dir, show=False)

    else:
        raise ValueError(f"Unknown branch: {branch}")


if __name__ == "__main__":
    main()
