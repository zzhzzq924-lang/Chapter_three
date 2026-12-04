"""P3-C52-RP5 final presentation-only training curves.

The script reads the unchanged RP2 CSV exports.  It does not retrain models,
alter source values, interpolate missing updates, or overwrite prior figures.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "results" / "p3_c52_rp2_training_curves"
OUT = ROOT / "results" / "p3_c52_rp5_training_curves_final"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [48481, 48482, 48483]
LABELS = ["独立训练1", "独立训练2", "独立训练3"]
COLORS = ["#9ecae1", "#f2a6a6", "#a1d99b"]
MEAN = "#1b1b1b"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["SimSun", "Times New Roman", "Microsoft YaHei", "DejaVu Serif"],
    "axes.unicode_minus": False,
    "svg.fonttype": "none",
})


def rolling(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    h = window // 2
    return np.asarray([
        values[max(0, i - h): min(len(values), i + h + 1)].mean()
        for i in range(len(values))
    ])


def display_curve(x: np.ndarray, values: np.ndarray, window: int = 1):
    """Return a shape-preserving display curve through real sampled values.

    This changes only the rendering resolution; the source CSV values are not
    changed and no new training observations are treated as data.
    """
    y = rolling(values, window) if window > 1 else np.asarray(values, dtype=float)
    xd = np.linspace(float(x[0]), float(x[-1]), max(len(x) * 5, 500))
    yd = PchipInterpolator(x, y)(xd)
    return xd, yd


def read_source() -> dict:
    with (SRC / "ppo_metrics_raw.csv").open(encoding="utf-8-sig", newline="") as f:
        ppo = list(csv.DictReader(f))
    with (SRC / "supervised_loss_raw.csv").open(encoding="utf-8-sig", newline="") as f:
        sup = list(csv.DictReader(f))
    result = {}
    for seed in SEEDS:
        p = [r for r in ppo if int(r["seed"]) == seed]
        s = [r for r in sup if int(r["seed"]) == seed]
        result[seed] = {
            "x": np.array([int(r["update"]) for r in p]),
            "reward": np.array([float(r["reward_mean"]) for r in p]),
            "loss": np.array([float(r["policy_loss_mean"]) for r in p]),
            "entropy": np.array([float(r["entropy_mean"]) for r in p]),
            "sx": np.array([int(r["epoch"]) for r in s]),
            "sloss": np.array([float(r["supervised_loss"]) for r in s]),
        }
    return result


def padded_limits(series: list[np.ndarray], window: int, lower: float | None = None,
                  upper: float | None = None, frac: float = 0.08) -> tuple[float, float]:
    smoothed = np.concatenate([rolling(v, window) for v in series])
    lo, hi = float(smoothed.min()), float(smoothed.max())
    pad = max((hi - lo) * frac, 1e-4)
    lo, hi = lo - pad, hi + pad
    if lower is not None:
        lo = max(lo, lower)
    if upper is not None:
        hi = min(hi, upper)
    return lo, hi


def draw_inset(ax, x, ys, window, xmax, ylabel):
    ia = inset_axes(ax, width="42%", height="42%", loc="lower right", borderpad=1.0)
    mask = x <= xmax
    for i, y in enumerate(ys):
        xd, yd = display_curve(x, y, window)
        im = xd <= xmax
        ia.plot(xd[im], yd[im], color=COLORS[i], lw=1.2, alpha=0.95)
    mean = np.mean([rolling(y, window) for y in ys], axis=0)
    md, mv = display_curve(x, mean, 1)
    im = md <= xmax
    ia.plot(md[im], mv[im], color=MEAN, lw=2.0)
    z = np.concatenate([rolling(y, window)[mask] for y in ys])
    p = max((z.max() - z.min()) * 0.12, 1e-4)
    ia.set_xlim(1, xmax)
    ia.set_ylim(z.min() - p, z.max() + p)
    ia.set_xlabel("更新", fontsize=7)
    ia.set_ylabel(ylabel, fontsize=7)
    ia.tick_params(labelsize=7)
    ia.grid(True, alpha=0.16)
    ia.spines[["top", "right"]].set_visible(False)
    ia.set_facecolor("white")


def plot_panel(ax, data, key, title, ylabel, window, limits):
    x = data[SEEDS[0]]["x"]
    ys = [data[s][key] for s in SEEDS]
    for i, y in enumerate(ys):
        xd, yd = display_curve(x, y, window)
        ax.plot(xd, yd, color=COLORS[i], lw=1.25, alpha=0.92)
    mean = np.mean([rolling(y, window) for y in ys], axis=0)
    md, mv = display_curve(x, mean, 1)
    ax.plot(md, mv, color=MEAN, lw=2.9)
    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xlabel("PPO策略更新次数")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1000)
    ax.set_ylim(*limits)
    ax.grid(True, alpha=0.16)
    ax.spines[["top", "right"]].set_visible(False)
    return x, ys


def main() -> None:
    data = read_source()
    x = data[SEEDS[0]]["x"]
    sx = data[SEEDS[0]]["sx"]
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.9), constrained_layout=False)

    # A/B limits are computed from actual smoothed data to avoid clipping real trends.
    _, ys = plot_panel(axs[0, 0], data, "reward", "（a）PPO训练批次平均奖励", "训练批次平均奖励", 31,
                       padded_limits([data[s]["reward"] for s in SEEDS], 31, 0.498, 0.518))
    # RP5: remove the inset and arrow lines from panel A for a cleaner thesis layout.
    axs[0, 0].text(0.04, 0.10, "前期快速提升，后期趋于稳定", transform=axs[0, 0].transAxes,
                   fontsize=9, color="#444", bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))

    _, ys = plot_panel(axs[0, 1], data, "loss", "（b）PPO策略损失", "Actor策略损失", 31,
                       padded_limits([data[s]["loss"] for s in SEEDS], 31, -0.1345, -0.1295))
    # RP5: no inset in panel B; retain compact text-only annotation.
    axs[0, 1].text(0.04, 0.10, "前期快速调整、后期稳定波动", transform=axs[0, 1].transAxes,
                   fontsize=9, color="#444", bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))

    # C: no recoverable full-resolution legacy series was found; use only current RP2 records.
    cys = [data[s]["sloss"] for s in SEEDS]
    for i, y in enumerate(cys):
        xd, yd = display_curve(sx, y, 21)
        axs[1, 0].plot(xd, yd, color=COLORS[i], lw=1.55, alpha=.95)
    cmean = np.mean([rolling(y, 21) for y in cys], axis=0)
    cmd, cmv = display_curve(sx, cmean, 1)
    axs[1, 0].plot(cmd, cmv, color=MEAN, lw=2.9)
    axs[1, 0].axvline(60, color="#777", ls="--", lw=.8)
    axs[1, 0].axvline(160, color="#555", ls="--", lw=1.0)
    axs[1, 0].text(63, .57, "前期快速下降", fontsize=8.5, color="#555")
    axs[1, 0].text(163, .53, "160轮后：下降幅度减小，进入收敛观察段", fontsize=8.5, color="#555",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))
    axs[1, 0].text(112, .18, "中后期下降趋缓", fontsize=8.5, color="#555")
    axs[1, 0].text(112, .27, "真实记录约0.64 → 约0.12", fontsize=8.7, color="#333",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))
    # A late-stage zoom makes the real post-160 decline visible without inventing points.
    ci = inset_axes(axs[1, 0], width="34%", height="32%", loc="upper right", borderpad=1.0)
    late = sx >= 140
    for i, y in enumerate(cys):
        xd, yd = display_curve(sx, y, 21)
        im = xd >= 140
        ci.plot(xd[im], yd[im], color=COLORS[i], lw=1.05)
    im = cmd >= 140
    ci.plot(cmd[im], cmv[im], color=MEAN, lw=2.1)
    ci.axvline(160, color="#555", ls="--", lw=.7)
    ci.set_xlim(140, 200)
    ci.set_title("160轮后局部", fontsize=7, pad=2)
    ci.tick_params(labelsize=6)
    ci.grid(True, alpha=.14)
    ci.spines[["top", "right"]].set_visible(False)
    axs[1, 0].set_title("（c）监督预训练损失", fontsize=12, pad=8)
    axs[1, 0].set_xlabel("监督训练轮数")
    axs[1, 0].set_ylabel("二元交叉熵损失")
    axs[1, 0].set_xlim(1, 200)
    axs[1, 0].set_ylim(.08, .68)
    axs[1, 0].grid(True, alpha=.16)
    axs[1, 0].spines[["top", "right"]].set_visible(False)

    # D: light-touch refinement only.
    _, ys = plot_panel(axs[1, 1], data, "entropy", "（d）策略熵", "策略熵", 81, (0, .255))
    axs[1, 1].annotate("探索程度较高", xy=(35, .15), xytext=(150, .20),
                       arrowprops=dict(arrowstyle="->", color="#444", lw=.8), fontsize=9, color="#333")
    axs[1, 1].annotate("动作选择趋于集中", xy=(760, .015), xytext=(560, .085),
                       arrowprops=dict(arrowstyle="->", color="#444", lw=.8), fontsize=9, color="#333")

    handles = [plt.Line2D([0], [0], color=COLORS[i], lw=2, label=LABELS[i]) for i in range(3)]
    handles.append(plt.Line2D([0], [0], color=MEAN, lw=3, label="三次训练均值"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .985), ncol=4,
               frameon=False, fontsize=9)
    fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.86, wspace=.25, hspace=.34)
    fig.savefig(OUT / "fig_p3_c52_rp5_training_convergence_final.png", dpi=600,
                bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig_p3_c52_rp5_training_convergence_final.svg", format="svg",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metadata = {
        "source": str(SRC), "seeds": SEEDS,
        "ppo_records_per_seed": {str(s): int(len(data[s]["x"])) for s in SEEDS},
        "supervised_records_per_seed": {str(s): int(len(data[s]["sx"])) for s in SEEDS},
        "ppo_smoothing_window": 31, "supervised_smoothing_window": 21,
        "entropy_smoothing_window": 81, "legacy_supervised_curve_recovered": False,
        "legacy_search_scope": ["local results", "local scripts", "PR #26 branch files"],
        "data_changed": False, "training_changed": False, "formal_test_accessed": False,
    }
    (OUT / "figure_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "RP5_FINAL_FIGURES_REPORT.md").write_text(
        "# P3-C52-RP5训练曲线最终美化报告\n\n"
        "A、B图去除了局部小图和直线箭头，并使用基于真实采样点的形状保持平滑显示，改善曲线连续性；D图仅轻微调整。C图增加160轮后真实数据局部观察窗。显示平滑不改变CSV数值。\n\n"
        "已检索本地results、训练脚本、历史监督训练摘要及PR #26当前分支文件，未找到包含完整"
        "‘约160轮后趋稳’记录的旧版逐轮监督损失序列；仅发现旧版检查点摘要（1/50/100/200轮），"
        "不足以恢复完整曲线。因此C图严格使用当前RP2真实200轮数据，采用21轮平滑，并表述为"
        "‘损失持续下降且中后期下降幅度减小’，不宣称完全收敛。原始数据、模型和训练记录均未修改。\n",
        encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

