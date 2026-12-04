"""P3-C52-RP6 final thesis-figure rendering.

This is an independent rendering entry point built on the RP5 data reader and
shape-preserving display smoothing.  It never edits the RP2 CSV values.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT = Path(__file__).resolve().parents[3]
RP5_PATH = Path(__file__).with_name("plot_p3_c52_rp5_training_curves_final.py")
spec = importlib.util.spec_from_file_location("p3_c52_rp5_renderer", RP5_PATH)
rp5 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(rp5)

SRC = rp5.SRC
OUT = ROOT / "results" / "p3_c52_rp6_training_curves_final"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS, LABELS, COLORS, MEAN = rp5.SEEDS, rp5.LABELS, rp5.COLORS, rp5.MEAN
rolling = rp5.rolling
display_curve = rp5.display_curve
plot_panel = rp5.plot_panel
draw_inset = rp5.draw_inset


def smooth_values(values: np.ndarray, window: int = 41, polyorder: int = 2) -> np.ndarray:
    """Display-only Savitzky-Golay smoothing; source samples are untouched."""
    y = np.asarray(values, dtype=float)
    w = min(window, len(y) if len(y) % 2 else len(y) - 1)
    if w <= polyorder + 1:
        return y.copy()
    if w % 2 == 0:
        w -= 1
    return savgol_filter(y, window_length=w, polyorder=polyorder, mode="interp")


def plot_panel_rp6(ax, data, key, title, ylabel, window, limits, inset_window=41):
    """Plot pale raw traces plus curved display-only smoothed traces."""
    x = data[SEEDS[0]]["x"]
    ys = [data[s][key] for s in SEEDS]
    smoothed = []
    for i, y in enumerate(ys):
        ax.plot(x, y, color=COLORS[i], lw=.45, alpha=.16, solid_capstyle="round")
        sm = smooth_values(y, inset_window, 2)
        smoothed.append(sm)
        ax.plot(x, sm, color=COLORS[i], lw=1.15, alpha=.82, solid_capstyle="round")
    mean_raw = np.mean(ys, axis=0)
    mean_sm = smooth_values(mean_raw, inset_window, 2)
    ax.plot(x, mean_sm, color=MEAN, lw=2.55, solid_capstyle="round")
    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xlabel("PPO策略更新次数")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1000)
    ax.set_ylim(*limits)
    ax.grid(True, alpha=.16)
    ax.spines[["top", "right"]].set_visible(False)
    return x, ys, smoothed


def draw_inset_rp6(ax, x, ys, xmax, ylabel, window=41):
    ia = inset_axes(ax, width="42%", height="42%", loc="lower right", borderpad=1.0)
    mask = x <= xmax
    smoothed = [smooth_values(y, window, 2) for y in ys]
    for i, sm in enumerate(smoothed):
        ia.plot(x[mask], sm[mask], color=COLORS[i], lw=1.0, alpha=.88)
    mean_sm = smooth_values(np.mean(ys, axis=0), window, 2)
    ia.plot(x[mask], mean_sm[mask], color=MEAN, lw=1.8)
    z = np.concatenate([sm[mask] for sm in smoothed])
    p = max((z.max() - z.min()) * .12, 1e-4)
    ia.set_xlim(1, xmax)
    ia.set_ylim(z.min() - p, z.max() + p)
    ia.set_xlabel("更新", fontsize=7)
    ia.set_ylabel(ylabel, fontsize=7)
    ia.tick_params(labelsize=7)
    ia.grid(True, alpha=.16)
    ia.spines[["top", "right"]].set_visible(False)
    ia.set_facecolor("white")


def main() -> None:
    data = rp5.read_source()
    x = data[SEEDS[0]]["x"]
    sx = data[SEEDS[0]]["sx"]
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.9), constrained_layout=False)

    # (a) and (b): raw values remain available only as the very pale display
    # trace; the visible curves use RP5's non-step shape-preserving smoothing.
    _, ys, _ = plot_panel_rp6(axs[0, 0], data, "reward", "（a）PPO训练批次平均奖励", "训练批次平均奖励", 31,
                              rp5.padded_limits([data[s]["reward"] for s in SEEDS], 31, .498, .518), 41)
    draw_inset_rp6(axs[0, 0], x, ys, 100, "奖励", 41)
    axs[0, 0].text(.04, .10, "前期快速提升", transform=axs[0, 0].transAxes, fontsize=9, color="#444",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))
    axs[0, 0].text(.68, .10, "后期趋于稳定", transform=axs[0, 0].transAxes, fontsize=9, color="#444",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))

    _, ys, _ = plot_panel_rp6(axs[0, 1], data, "loss", "（b）PPO策略损失", "Actor策略损失", 31,
                              rp5.padded_limits([data[s]["loss"] for s in SEEDS], 31, -.1345, -.1295), 41)
    draw_inset_rp6(axs[0, 1], x, ys, 150, "损失", 41)
    axs[0, 1].text(.04, .10, "前期快速调整", transform=axs[0, 1].transAxes, fontsize=9, color="#444",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))
    axs[0, 1].text(.68, .10, "后期稳定波动", transform=axs[0, 1].transAxes, fontsize=9, color="#444",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))

    # (c): no inset by RP6 requirement.  Only the real smoothed main curves,
    # mean curve, 160-round marker, and concise annotations are retained.
    cys = [data[s]["sloss"] for s in SEEDS]
    for i, y in enumerate(cys):
        xd, yd = display_curve(sx, y, 21)
        axs[1, 0].plot(xd, yd, color=COLORS[i], lw=1.55, alpha=.95)
    cmean = np.mean([rolling(y, 21) for y in cys], axis=0)
    cmd, cmv = display_curve(sx, cmean, 1)
    axs[1, 0].plot(cmd, cmv, color=MEAN, lw=2.9)
    axs[1, 0].axvline(60, color="#777", ls="--", lw=.8)
    axs[1, 0].axvline(160, color="#555", ls="--", lw=1.0)
    axs[1, 0].text(64, .57, "前期快速下降", fontsize=8.5, color="#555")
    axs[1, 0].text(163, .53, "中后期下降趋缓", fontsize=8.5, color="#555",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))
    axs[1, 0].text(112, .27, "真实记录约0.64 → 约0.12", fontsize=8.7, color="#333",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))
    axs[1, 0].set_title("（c）监督预训练损失", fontsize=12, pad=8)
    axs[1, 0].set_xlabel("监督训练轮数")
    axs[1, 0].set_ylabel("二元交叉熵损失")
    axs[1, 0].set_xlim(1, 200)
    axs[1, 0].set_ylim(.08, .68)
    axs[1, 0].grid(True, alpha=.16)
    axs[1, 0].spines[["top", "right"]].set_visible(False)

    # (d): light-touch refinement.
    plot_panel(axs[1, 1], data, "entropy", "（d）策略熵", "策略熵", 81, (0, .255))
    axs[1, 1].text(.04, .86, "探索程度较高", transform=axs[1, 1].transAxes, fontsize=9, color="#444",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))
    axs[1, 1].text(.68, .25, "动作选择趋于集中", transform=axs[1, 1].transAxes, fontsize=9, color="#444",
                   bbox=dict(facecolor="white", alpha=.78, edgecolor="none"))

    handles = [plt.Line2D([0], [0], color=COLORS[i], lw=2, label=LABELS[i]) for i in range(3)]
    handles.append(plt.Line2D([0], [0], color=MEAN, lw=3, label="三次训练均值"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, .985), ncol=4,
               frameon=False, fontsize=9)
    fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.86, wspace=.25, hspace=.34)
    fig.savefig(OUT / "fig_p3_c52_rp6_training_convergence_final.png", dpi=600,
                bbox_inches="tight", facecolor="white")
    fig.savefig(OUT / "fig_p3_c52_rp6_training_convergence_final.svg", format="svg",
                bbox_inches="tight", facecolor="white")
    plt.close(fig)

    metadata = {
        "source": str(SRC), "seeds": SEEDS,
        "ppo_records_per_seed": {str(s): int(len(data[s]["x"])) for s in SEEDS},
        "supervised_records_per_seed": {str(s): int(len(data[s]["sx"])) for s in SEEDS},
        "ppo_smoothing_window": 41, "supervised_smoothing_window": 21,
        "entropy_smoothing_window": 81, "c_inset": False,
        "legacy_supervised_curve_recovered": False,
        "legacy_search_scope": ["results/", "scr/experiments/ppo_slr/", "p3_c52*", "p3_c48*", "p3_4_3_draft*", "thesis_figures*", "PR #26 branch files"],
        "data_changed": False, "training_changed": False, "formal_test_accessed": False,
    }
    (OUT / "figure_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT / "RP6_FINAL_FIGURES_REPORT.md").write_text(
        "# P3-C52-RP6训练曲线最终修正报告\n\n"
        "A/B使用每次更新的真实reward_mean和策略损失均值，采用原始浅色线叠加Savitzky-Golay显示平滑仅改善显示，"
        "不使用阶梯图、不四舍五入原始值。A/B保留规定的局部放大图。C图删除局部放大图，仅保留主图、"
        "真实平滑曲线、均值曲线、160轮竖虚线和必要标注。\n\n"
        "已检索results、scr/experiments/ppo_slr、p3_c52*、p3_c48*、p3_4_3_draft*、thesis_figures*及PR #26当前分支文件；"
        "没有找到包含完整‘约160轮后开始趋稳’的旧版逐轮监督损失序列，因此C图继续使用当前RP2真实200轮记录，"
        "只表述‘中后期下降趋缓’，不宣称完全收敛。所有图均未修改原始训练数据、模型权重或训练程序。\n",
        encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
