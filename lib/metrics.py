

import numpy as np
import torch
import torch.nn.functional as F


# -----------------------------------------------------------------------------
# NOTE
# -----
# This repo is primarily TSAD (time-series anomaly detection) and uses a
# forecasting-style predictor as one scoring branch.
#
# For TSAD, the *evaluation* pipeline (lib/evaluate.py) aggregates prediction
# errors as:
#   (1) horizon aggregation (max/mean/sum over prediction horizon)
#   (2) top-k feature selection (per sample)
#   (3) feature aggregation (sum/mean/max over selected features)
#
# To better align training with evaluation, we add a differentiable
# TopK×Horizon loss family here.
#
# These functions are used by branch/run.py (LLM-only / Mamba-only training).
# -----------------------------------------------------------------------------

def masked_mape_np(y_true, y_pred, null_val=np.nan):
    if type(y_pred) == torch.Tensor:
        y_true = y_true.detach().cpu().numpy()
        y_pred = y_pred.detach().cpu().numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            # mask = np.not_equal(y_true, null_val)
            mask = (y_true > null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mape = np.abs(np.divide(np.subtract(y_pred, y_true).astype('float32'),
                      y_true))
        mape = np.nan_to_num(mask * mape)
        return np.mean(mape) * 100

def masked_rmse_np(y_true, y_pred, null_val=np.nan):
    return np.sqrt(masked_mse_np(y_true=y_true,y_pred=y_pred, null_val=null_val))

def masked_mse_np(y_true, y_pred, null_val=np.nan):
    if type(y_pred) == torch.Tensor:
        y_true = y_true.detach().cpu().numpy()
        y_pred = y_pred.detach().cpu().numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            # mask = np.not_equal(labels, null_val)
            mask = (y_true > null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        rmse = np.square(np.subtract(y_pred, y_true)).astype('float32')
        rmse = np.nan_to_num(rmse * mask)
        return np.mean(rmse)

def masked_mae_np(y_true, y_pred, null_val=np.nan):
    if type(y_pred) == torch.Tensor:
        y_true = y_true.detach().cpu().numpy()
        y_pred = y_pred.detach().cpu().numpy()
    with np.errstate(divide='ignore', invalid='ignore'):
        if np.isnan(null_val):
            mask = ~np.isnan(y_true)
        else:
            # mask = np.not_equal(labels, null_val)
            mask = (y_true > null_val)
        mask = mask.astype('float32')
        mask /= np.mean(mask)
        mae = np.abs(np.subtract(y_pred, y_true)).astype('float32')
        mae = np.nan_to_num(mae * mask)
        return np.mean(mae)

def masked_mse(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        # mask = (labels!=null_val)
        mask = (labels>null_val)
    
    mask = mask.float()
    mask /= torch.mean((mask))
    
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = (preds-labels)**2
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)

def masked_rmse(preds, labels, null_val=np.nan):
    return torch.sqrt(masked_mse(preds=preds, labels=labels, null_val=null_val))


def masked_mae(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        # mask = (labels!=null_val)
        mask = (labels>null_val)
    mask = mask.float()
    mask /=  torch.mean((mask))
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds-labels)
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)


def masked_mape(preds, labels, null_val=np.nan):
    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        # mask = (labels!=null_val)
        mask = (labels>null_val)
    
    mask = mask.float()
    mask /=  torch.mean((mask))
    
    mask = torch.where(torch.isnan(mask), torch.zeros_like(mask), mask)
    loss = torch.abs(preds-labels)/labels
    loss = loss * mask
    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return torch.mean(loss)*100


def All_Metrics(true,pred, mask1, mask2):
    #mask1 filter the very small value,
    # mask2 filter the value lower than a defined threshold
    assert type(pred) == type(true)
    if type(pred) == np.ndarray:
        mae  = masked_mae_np(true, pred, mask1)
        rmse = masked_rmse_np(true, pred, mask1)
        mape = masked_mape_np(true, pred, mask2)
    elif type(pred) == torch.Tensor:
        mae  = masked_mae(pred, true, mask1)
        rmse = masked_rmse(pred, true, mask1)
        mape = masked_mape(pred, true, mask2)
    else:
        raise TypeError
    return mae, rmse, mape


# init loss function
def masked_mse_loss(mask_value = 0.):
    def loss(preds, labels):
        mse = masked_mse(preds,labels,null_val=mask_value)
        return mse
    return loss

def masked_mae_loss(mask_value = 0.):
    def loss(preds, labels):
        mae = masked_mae(preds,labels,null_val=mask_value)
        return mae
    return loss

## loss_func = nn.MSELoss(reduction='mean')
def loss_func(y_pred, y_true):
    loss = F.mse_loss(y_pred, y_true, reduction='mean')

    return loss


# -----------------------------------------------------------------------------
# TSAD-aligned predictor losses
# -----------------------------------------------------------------------------


def _reduce(x: torch.Tensor, how: str, dim: int):
    how = str(how).lower()
    if how == 'mean':
        return x.mean(dim=dim)
    if how == 'sum':
        return x.sum(dim=dim)
    if how == 'max':
        return x.max(dim=dim).values
    raise ValueError(f"Unknown reduce='{how}'. Use mean/sum/max.")


def _masked_elementwise_loss(
    preds,
    labels: torch.Tensor,
    *,
    base: str = 'mse',
    null_val: float = np.nan,
    huber_delta: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (loss_per_elem, mask_float) with the same shape as preds.

    The mask follows the repo convention:
      - if null_val is nan: mask = ~isnan(labels)
      - else:              mask = labels > null_val
    """

    if np.isnan(null_val):
        mask = ~torch.isnan(labels)
    else:
        mask = labels > float(null_val)
    mask_f = mask.float()

    mu = preds
    log_var = None
    if isinstance(preds, (tuple, list)):
        if len(preds) < 1:
            raise ValueError("preds tuple/list is empty")
        mu = preds[0]
        if len(preds) > 1:
            log_var = preds[1]

    b = str(base).lower()
    if b == 'mse':
        loss = (mu - labels) ** 2
    elif b == 'mae':
        loss = (mu - labels).abs()
    elif b == 'huber':
        # smooth_l1_loss supports beta in newer torch; fallback if missing
        try:
            loss = F.smooth_l1_loss(mu, labels, beta=float(huber_delta), reduction='none')
        except TypeError:
            loss = F.smooth_l1_loss(mu, labels, reduction='none')
    elif b in ('nll', 'gauss_nll', 'gaussian_nll'):
        if log_var is None:
            raise ValueError("base='nll' requires preds=(mu, log_var)")
        # Gaussian negative log-likelihood (ignoring constant term)
        inv_var = torch.exp(-log_var)
        loss = 0.5 * ((mu - labels) ** 2 * inv_var + log_var)
    else:
        raise ValueError(f"Unknown base loss '{base}'. Use mse/mae/huber/nll.")

    loss = torch.where(torch.isnan(loss), torch.zeros_like(loss), loss)
    return loss, mask_f


def masked_gaussian_nll(preds, labels, *, null_val: float = -0.01, eps: float = 1e-8) -> torch.Tensor:
    """Masked Gaussian NLL.

    preds should be (mu, log_var) with the same shape as labels.
    """

    elem, mask = _masked_elementwise_loss(preds, labels, base='nll', null_val=null_val)
    elem = elem * mask
    denom = mask.sum() + float(eps)
    return elem.sum() / denom


def topk_horizon_loss(
    preds,
    labels: torch.Tensor,
    *,
    base: str = 'mse',
    topk: int = 1,
    horizon_agg: str = 'max',
    feature_agg: str = 'sum',
    null_val: float = -0.01,
    huber_delta: float = 1.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """TopK×Horizon loss aligned with lib/evaluate.py aggregation.

    Shapes
    ------
    preds/labels: [B, H, N, C]

    Procedure
    ---------
    1) elementwise base loss (mse/mae/huber)
    2) reduce over channel C -> per-node per-horizon loss [B,H,N]
    3) aggregate over horizon H (max/mean/sum) -> [B,N]
    4) select top-k nodes per sample -> [B,k]
    5) aggregate over selected nodes (sum/mean/max) -> [B]
    6) batch mean -> scalar
    """

    pred0 = preds[0] if isinstance(preds, (tuple, list)) else preds
    if pred0.shape != labels.shape:
        raise ValueError(f"preds/labels shape mismatch: {tuple(pred0.shape)} vs {tuple(labels.shape)}")
    if pred0.dim() != 4:
        raise ValueError(f"Expected preds/labels [B,H,N,C], got {tuple(pred0.shape)}")

    B, H, N, C = pred0.shape
    k = int(topk)
    if k <= 0:
        # no top-k selection -> behave like mean over features after horizon agg
        k = N
    k = min(k, N)

    elem_loss, mask = _masked_elementwise_loss(preds, labels, base=base, null_val=null_val, huber_delta=huber_delta)
    elem_loss = elem_loss * mask

    # Reduce over channels with masking (avoid bias when some channels are invalid)
    valid_c = mask.sum(dim=-1)  # [B,H,N]
    loss_sum_c = elem_loss.sum(dim=-1)  # [B,H,N]
    loss_hn = loss_sum_c / (valid_c + eps)  # [B,H,N]

    # Horizon aggregation
    ha = str(horizon_agg).lower()
    if ha == 'mean':
        valid_h = (valid_c > 0).float().sum(dim=1)  # [B,N]
        loss_n = loss_hn.sum(dim=1) / (valid_h + eps)
    elif ha == 'sum':
        loss_n = loss_hn.sum(dim=1)
    elif ha == 'max':
        loss_n = loss_hn.max(dim=1).values
    else:
        raise ValueError(f"Unknown horizon_agg='{horizon_agg}'. Use mean/sum/max.")

    # Top-k selection per sample along feature dim
    top_vals = torch.topk(loss_n, k=k, dim=-1, largest=True, sorted=False).values  # [B,k]

    # Feature aggregation over the selected nodes
    fa = str(feature_agg).lower()
    if fa == 'mean':
        per_sample = top_vals.mean(dim=-1)
    elif fa == 'sum':
        per_sample = top_vals.sum(dim=-1)
    elif fa == 'max':
        per_sample = top_vals.max(dim=-1).values
    else:
        raise ValueError(f"Unknown feature_agg='{feature_agg}'. Use mean/sum/max.")

    return per_sample.mean()


def build_pred_loss(
    *,
    pred_loss_type: str = 'mse',
    mask_value: float = -0.01,
    topk: int = 1,
    horizon_agg: str = 'max',
    feature_agg: str = 'sum',
    huber_delta: float = 1.0,
    mix_alpha: float = 0.3,
    mix_topk_base: str = 'mse',
):
    """Build a predictor loss function.

    Args are designed to be wired directly from branch/run.py CLI.
    """

    t = str(pred_loss_type).lower()

    def _loss(preds, labels: torch.Tensor) -> torch.Tensor:
        """Loss wrapper that supports both deterministic and Gaussian heads.

        - deterministic head: preds is a Tensor
        - gaussian head     : preds is (mu, log_var)
        """

        mu = preds[0] if isinstance(preds, (tuple, list)) else preds

        if t == 'mse':
            return masked_mse(mu, labels, null_val=mask_value)

        if t in ('nll', 'gauss_nll', 'gaussian_nll'):
            return masked_gaussian_nll(preds, labels, null_val=mask_value)

        if t == 'topk_mse':
            return topk_horizon_loss(
                preds,
                labels,
                base='mse',
                topk=topk,
                horizon_agg=horizon_agg,
                feature_agg=feature_agg,
                null_val=mask_value,
                huber_delta=huber_delta,
            )

        if t in ('topk_nll', 'topk_gauss_nll', 'topk_gaussian_nll'):
            return topk_horizon_loss(
                preds,
                labels,
                base='nll',
                topk=topk,
                horizon_agg=horizon_agg,
                feature_agg=feature_agg,
                null_val=mask_value,
                huber_delta=huber_delta,
            )

        if t == 'topk_mae':
            return topk_horizon_loss(
                preds,
                labels,
                base='mae',
                topk=topk,
                horizon_agg=horizon_agg,
                feature_agg=feature_agg,
                null_val=mask_value,
                huber_delta=huber_delta,
            )

        if t == 'topk_huber':
            return topk_horizon_loss(
                preds,
                labels,
                base='huber',
                topk=topk,
                horizon_agg=horizon_agg,
                feature_agg=feature_agg,
                null_val=mask_value,
                huber_delta=huber_delta,
            )

        if t == 'mix':
            # (1-a)*MSE(mu) + a*TopK(base=mix_topk_base)
            a = float(mix_alpha)
            a = max(0.0, min(1.0, a))
            base_mse = masked_mse(mu, labels, null_val=mask_value)
            topk_loss = topk_horizon_loss(
                preds,
                labels,
                base=str(mix_topk_base).lower(),
                topk=topk,
                horizon_agg=horizon_agg,
                feature_agg=feature_agg,
                null_val=mask_value,
                huber_delta=huber_delta,
            )
            return (1.0 - a) * base_mse + a * topk_loss

        if t in ('mix_nll', 'mix_gauss_nll', 'mix_gaussian_nll'):
            # (1-a)*NLL + a*TopK(base=mix_topk_base)
            a = float(mix_alpha)
            a = max(0.0, min(1.0, a))
            base_nll = masked_gaussian_nll(preds, labels, null_val=mask_value)
            topk_loss = topk_horizon_loss(
                preds,
                labels,
                base=str(mix_topk_base).lower(),
                topk=topk,
                horizon_agg=horizon_agg,
                feature_agg=feature_agg,
                null_val=mask_value,
                huber_delta=huber_delta,
            )
            return (1.0 - a) * base_nll + a * topk_loss

        raise ValueError(
            f"Unknown pred_loss_type='{pred_loss_type}'. "
            "Use mse/nll/topk_mse/topk_nll/topk_mae/topk_huber/mix/mix_nll."
        )

    return _loss

if __name__ == '__main__':
    x = np.array([[1, 2, 3, 3],
                  [2, 0, 4, 4]])
    y = np.array([[0, 3, 4, 5],
                  [1, 2, 3, 4]])
    res = All_Metrics(y, x, 0, 1)
    print(res)