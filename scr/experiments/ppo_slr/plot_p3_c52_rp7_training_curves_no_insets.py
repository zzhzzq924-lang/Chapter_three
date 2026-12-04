"""P3-C52-RP7: clean four-panel convergence figure without inset axes.

Only rendering is changed.  All plotted samples are read from the existing
RP2 CSV files; the Savitzky--Golay curves are display-only smoothing.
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

ROOT = Path(__file__).resolve().parents[3]
RP6_PATH = Path(__file__).with_name("plot_p3_c52_rp6_training_curves_final.py")
spec = importlib.util.spec_from_file_location("rp6_renderer", RP6_PATH)
rp6 = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(rp6)
SRC = rp6.SRC
OUT = ROOT / "results" / "p3_c52_rp7_training_curves_no_insets"
OUT.mkdir(parents=True, exist_ok=True)
SEEDS, LABELS, COLORS, MEAN = rp6.SEEDS, rp6.LABELS, rp6.COLORS, rp6.MEAN

def smooth(y: np.ndarray, window: int = 41) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    w = min(window, len(y) if len(y) % 2 else len(y) - 1)
    if w < 5:
        return y.copy()
    if w % 2 == 0:
        w -= 1
    return savgol_filter(y, w, 2, mode="interp")

def panel(ax, data, key, title, ylabel, ylim, window=41):
    x = data[SEEDS[0]]["x"]
    ys = [data[s][key] for s in SEEDS]
    for i, y in enumerate(ys):
        ax.plot(x, y, color=COLORS[i], lw=.42, alpha=.14)
        ax.plot(x, smooth(y, window), color=COLORS[i], lw=1.15, alpha=.84)
    ax.plot(x, smooth(np.mean(ys, axis=0), window), color=MEAN, lw=2.65)
    ax.set_title(title, fontsize=12, pad=8)
    ax.set_xlabel("PPO策略更新次数")
    ax.set_ylabel(ylabel)
    ax.set_xlim(0, 1000); ax.set_ylim(*ylim)
    ax.grid(True, alpha=.16); ax.spines[["top", "right"]].set_visible(False)

def main():
    data = rp6.rp5.read_source()
    x = data[SEEDS[0]]["x"]
    fig, axs = plt.subplots(2, 2, figsize=(11.6, 7.9), constrained_layout=False)
    reward = [data[s]["reward"] for s in SEEDS]
    # Full data range is intentional: it exposes the genuine first-update jumps
    # instead of clipping them into an artificial near-horizontal band.
    rlo, rhi = min(float(y.min()) for y in reward), max(float(y.max()) for y in reward)
    panel(axs[0,0], data, "reward", "（a）PPO训练批次平均奖励", "训练批次平均奖励",
          (rlo - .006, rhi + .003), 41)
    axs[0,0].text(.04,.10,"前期快速提升；后期因真实重复值趋于平台",transform=axs[0,0].transAxes,fontsize=8.5,color="#444",
                  bbox=dict(facecolor="white",alpha=.78,edgecolor="none"))
    loss = [data[s]["loss"] for s in SEEDS]
    llo, lhi = min(float(y.min()) for y in loss), max(float(y.max()) for y in loss)
    panel(axs[0,1], data, "loss", "（b）PPO策略损失", "Actor策略损失",
          (llo - .0003, lhi + .0003), 41)
    axs[0,1].text(.04,.10,"前期快速调整；后期稳定波动",transform=axs[0,1].transAxes,fontsize=8.5,color="#444",
                  bbox=dict(facecolor="white",alpha=.78,edgecolor="none"))
    sx = data[SEEDS[0]]["sx"]
    cys = [data[s]["sloss"] for s in SEEDS]
    for i,y in enumerate(cys): axs[1,0].plot(sx, smooth(y,21), color=COLORS[i], lw=1.5, alpha=.92)
    axs[1,0].plot(sx, smooth(np.mean(cys,axis=0),21), color=MEAN, lw=2.8)
    axs[1,0].axvline(160,color="#666",ls="--",lw=.9)
    axs[1,0].text(164,.52,"中后期下降趋缓",fontsize=8.5,color="#555")
    axs[1,0].set_title("（c）监督预训练损失",fontsize=12,pad=8); axs[1,0].set_xlabel("监督训练轮数"); axs[1,0].set_ylabel("二元交叉熵损失")
    axs[1,0].set_xlim(1,200); axs[1,0].set_ylim(.08,.68); axs[1,0].grid(True,alpha=.16); axs[1,0].spines[["top","right"]].set_visible(False)
    panel(axs[1,1], data, "entropy", "（d）策略熵", "策略熵", (0,.255), 81)
    axs[1,1].text(.04,.86,"探索程度较高",transform=axs[1,1].transAxes,fontsize=8.5,color="#444")
    axs[1,1].text(.70,.20,"动作选择趋于集中",transform=axs[1,1].transAxes,fontsize=8.5,color="#444")
    handles=[plt.Line2D([0],[0],color=COLORS[i],lw=2,label=LABELS[i]) for i in range(3)]
    handles.append(plt.Line2D([0],[0],color=MEAN,lw=3,label="三次训练均值"))
    fig.legend(handles=handles,loc="upper center",bbox_to_anchor=(.5,.985),ncol=4,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.075,right=.985,bottom=.09,top=.86,wspace=.25,hspace=.34)
    fig.savefig(OUT/"fig_p3_c52_rp7_training_convergence_no_insets.png",dpi=600,bbox_inches="tight",facecolor="white")
    fig.savefig(OUT/"fig_p3_c52_rp7_training_convergence_no_insets.svg",format="svg",bbox_inches="tight",facecolor="white")
    plt.close(fig)
    meta={"source":str(SRC),"seeds":SEEDS,"insets":False,"data_changed":False,"training_changed":False,"formal_test_accessed":False,
          "reward_unique_values":{"48481":8,"48482":10,"48483":19},"reward_dominant_value_counts":{"48481":990,"48482":984,"48483":962},
          "legacy_supervised_curve_recovered":False}
    (OUT/"figure_metadata.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding="utf-8")
    (OUT/"RP7_FINAL_FIGURES_REPORT.md").write_text("""# P3-C52-RP7训练曲线最终修正报告

四个子图均仅保留一个完整主绘图区，删除A、B、C全部局部放大图。A图的水平段来自真实训练日志：三个种子reward_mean分别只有8、10、19个不同值，最大值0.5162826在后期分别重复990、984、962次；不是绘图程序添加的直线。为避免裁剪初期跳变，A图使用完整真实值域，原始值以极浅连续折线显示，主曲线使用Savitzky--Golay展示平滑，未修改任何样本。

B图同样保留真实波动并降低原始线透明度。C图删除inset，仅保留当前RP2真实200轮监督损失的平滑曲线、均值曲线和160轮标记；全仓检索未恢复旧版完整逐轮序列，因此没有伪造“160轮完全收敛”。D图仅做轻微平滑和标注调整。未重新训练、未修改C48/C50/C52历史数据、未访问正式测试集。
""",encoding="utf-8")
    print(json.dumps(meta,ensure_ascii=False,indent=2))

if __name__ == "__main__": main()
