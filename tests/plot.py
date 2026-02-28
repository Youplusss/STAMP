import numpy as np
import matplotlib.pyplot as plt

def generate_anomaly_demo(seed: int = 42, n: int = 350):
    rng = np.random.default_rng(seed)
    t = np.arange(n)

    # 1) 正常序列：季节性 + 缓慢趋势 + 噪声
    seasonal = 1.6 * np.sin(2 * np.pi * t / 40.0)
    base_trend = 0.002 * (t - 80)  # 轻微趋势
    noise = 0.10 * rng.standard_normal(n)
    y = seasonal + base_trend + noise

    # 2) 注入不同异常（时间区间可按需调整）
    # Global anomaly：单点尖峰（全局离群）
    global_t = 25
    y[global_t] -= 4.2

    # Contextual anomaly：在特定上下文内才“异常”（局部结构突变/相位扰动）
    ctx_l, ctx_r = 70, 78
    y[ctx_l:ctx_r] += 1.2 * np.sin(2 * np.pi * np.arange(ctx_r - ctx_l) / 6.0) + 0.6

    # Seasonal anomaly：季节模式“破坏”（局部频率/幅值异常）
    sea_l, sea_r = 110, 125
    local_t = np.arange(sea_r - sea_l)
    y[sea_l:sea_r] = (
        0.6 * y[sea_l:sea_r]
        + 2.2 * np.sin(2 * np.pi * local_t / 5.0)
        + 0.15 * rng.standard_normal(sea_r - sea_l)
    )

    # Trend anomaly：趋势/均值水平突变（level shift）
    tr_l, tr_r = 185, 200
    y[tr_l:] -= 3.6  # 从 tr_l 开始整体下移，形成趋势类异常

    # Shapelet anomaly：局部形状异常（短片段形态异常/模板片段）
    shp_l, shp_r = 288, 300
    # 用“平台+回落”的形状替换一小段
    seg_len = shp_r - shp_l
    shape = np.concatenate([
        np.linspace(-2.6, -2.6, seg_len // 2),
        np.linspace(-2.6, -3.2, seg_len - seg_len // 2)
    ])
    y[shp_l:shp_r] = shape + 0.05 * rng.standard_normal(seg_len)

    spans = {
        "Global":  (global_t - 1, global_t + 1, "#7aa6ff"),
        "Contextual": (ctx_l, ctx_r, "#7aa6ff"),
        "Seasonal": (sea_l, sea_r, "#ff9aa2"),
        "Trend": (tr_l, tr_r, "#ff9aa2"),
        "Shapelet": (shp_l, shp_r, "#ff9aa2"),
    }
    return t, y, spans, (global_t, ctx_l, ctx_r, sea_l, sea_r, tr_l, shp_l, shp_r)

def plot_anomaly_demo(save_prefix: str = "anomaly_types_demo", dpi: int = 400):
    t, y, spans, marks = generate_anomaly_demo()

    fig, ax = plt.subplots(figsize=(12.8, 3.8))

    # 主曲线
    ax.plot(t, y, linewidth=2)

    # 色块标注
    for name, (l, r, c) in spans.items():
        ax.axvspan(l, r, alpha=0.25, color=c, linewidth=0)

    # 箭头+标签（坐标可按版式微调）
    global_t, ctx_l, ctx_r, sea_l, sea_r, tr_l, shp_l, shp_r = marks

    ax.annotate("Global",
                xy=(global_t, y[global_t]),
                xytext=(10, y.min() + 1.8),
                arrowprops=dict(arrowstyle="->", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9))

    ax.annotate("Contextual",
                xy=(ctx_l + 2, y[ctx_l + 2]),
                xytext=(82, y.max() - 0.2),
                arrowprops=dict(arrowstyle="->", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9))

    ax.annotate("Seasonal",
                xy=(sea_l + 4, y[sea_l + 4]),
                xytext=(92, y.min() + 2.5),
                arrowprops=dict(arrowstyle="->", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9))

    ax.annotate("Trend",
                xy=(tr_l + 10, y[tr_l + 10]),
                xytext=(230, y.max() - 0.4),
                arrowprops=dict(arrowstyle="->", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9))

    ax.annotate("Shapelet",
                xy=(shp_l + 4, y[shp_l + 4]),
                xytext=(265, y.min() + 2.7),
                arrowprops=dict(arrowstyle="->", lw=1.5),
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="black", alpha=0.9))

    # 版式：更像论文插图
    ax.set_xlim(0, t.max())
    ax.set_xlabel("Time index")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.25)

    fig.tight_layout()

    # 导出：PNG（高清） + PDF（矢量）
    fig.savefig(f"{save_prefix}.png", dpi=dpi, bbox_inches="tight")
    fig.savefig(f"{save_prefix}.pdf", bbox_inches="tight")
    plt.close(fig)

if __name__ == "__main__":
    plot_anomaly_demo(save_prefix="fig_anomaly_types", dpi=500)