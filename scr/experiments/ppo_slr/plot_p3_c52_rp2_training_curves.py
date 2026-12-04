"""P3-C52-RP2: training curves rebuilt directly from all logged records.

The script is intentionally independent from the RP1 plotting entry point.
It does not alter training code, checkpoints, or historical figures.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT/'results/p3_c52_rp1_extended_training'
OUT = ROOT/'results/p3_c52_rp2_training_curves'; OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [48481,48482,48483]
COLORS = ['#9ecae1','#f2a6a6','#a1d99b']
LABELS = ['独立训练1','独立训练2','独立训练3']
plt.rcParams.update({
    'font.family':'serif',
    'font.serif':['SimSun','Times New Roman','Microsoft YaHei','DejaVu Serif'],
    'axes.unicode_minus':False,
    'svg.fonttype':'none',
    'mathtext.fontset':'stix',
})

def centered_mean(values, window):
    """Centered rolling mean with edge windows, no invented x points."""
    a=np.asarray(values,dtype=float); half=window//2; out=[]
    for i in range(len(a)):
        lo=max(0,i-half); hi=min(len(a),i+half+1); out.append(float(a[lo:hi].mean()))
    return out

def load_seed(seed):
    path=SRC/f'seed_{seed}'/'training_log.json'
    data=json.loads(path.read_text(encoding='utf8'))
    sup=[r for r in data if r.get('stage')=='supervised']
    ppo=[r for r in data if r.get('stage')=='ppo']
    checks=[]
    if len(sup)!=200 or [int(r['epoch']) for r in sup]!=list(range(1,201)):
        checks.append('supervised epochs are not exactly 1..200')
    updates=[int(r['update']) for r in ppo]
    if len(ppo)!=1000 or updates!=list(range(1,1001)) or len(set(updates))!=1000:
        checks.append('PPO updates are not exactly 1..1000 and unique')
    rows=[]
    for r in ppo:
        es=r.get('epochs') or []
        if len(es)!=4: checks.append(f"update {r.get('update')} has {len(es)} PPO epochs")
        rows.append({
            'seed':seed,'stage':'ppo','update':int(r['update']),
            'reward_mean':float(r.get('reward_mean',0.0)),
            'policy_loss_mean':float(np.mean([float(e['loss']) for e in es])) if es else np.nan,
            'entropy_mean':float(np.mean([float(e['entropy']) for e in es])) if es else np.nan,
            'heldout_validation_J':float((r.get('heldout_validation') or {}).get('mean_J')) if (r.get('heldout_validation') or {}).get('mean_J') is not None else ''
        })
    sup_rows=[{'seed':seed,'stage':'supervised','epoch':int(r['epoch']),'supervised_loss':float(r['loss'])} for r in sup]
    return sup_rows,rows,checks

def write_csvs(all_sup, all_ppo):
    with (OUT/'supervised_loss_raw.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['seed','stage','epoch','supervised_loss']); w.writeheader(); w.writerows(all_sup)
    with (OUT/'ppo_metrics_raw.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=['seed','stage','update','reward_mean','policy_loss_mean','entropy_mean','heldout_validation_J']); w.writeheader(); w.writerows(all_ppo)

def plot(all_sup, all_ppo):
    fig,axs=plt.subplots(2,2,figsize=(11,7.4),constrained_layout=False)
    ppo_by={s:[r for r in all_ppo if r['seed']==s] for s in SEEDS}; sup_by={s:[r for r in all_sup if r['seed']==s] for s in SEEDS}
    panels=[('reward_mean','(a) PPO训练批次平均奖励','训练批次平均奖励','update'),('policy_loss_mean','(b) PPO策略损失','Actor策略损失','update'),('supervised_loss','(c) 监督预训练损失','二元交叉熵损失','epoch'),('entropy_mean','(d) 策略熵','策略熵','update')]
    for ax,(key,title,ylabel,xkind) in zip(axs.flat,panels):
        raw=[]; smooth=[]; x=None
        for i,s in enumerate(SEEDS):
            src=ppo_by[s] if xkind=='update' else sup_by[s]
            x=[int(r['update'] if xkind=='update' else r['epoch']) for r in src]
            y=[float(r[key]) for r in src]
            raw.append(y); smooth.append(centered_mean(y,31 if xkind=='update' else 11))
            ax.plot(x,y,color=COLORS[i],lw=.45,alpha=.28)
            ax.plot(x,smooth[-1],color=COLORS[i],lw=1.35,alpha=.95)
        mean=np.mean(np.asarray(smooth,dtype=float),axis=0)
        ax.plot(x,mean,color='#222222',lw=2.45)
        ax.set_title(title,fontsize=12); ax.set_xlabel('PPO策略更新次数' if xkind=='update' else '监督训练轮数',fontsize=10); ax.set_ylabel(ylabel,fontsize=10)
        ax.grid(True,alpha=.25); ax.spines[['top','right']].set_visible(False)
        if xkind=='update': ax.set_xlim(1,1000)
        else: ax.set_xlim(1,200)
    handles=[plt.Line2D([0],[0],color=COLORS[i],lw=1.8,label=LABELS[i]) for i in range(3)] + [plt.Line2D([0],[0],color='#222222',lw=2.8,label='三次训练均值')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.985),ncol=4,frameon=False,fontsize=9)
    fig.subplots_adjust(left=.08,right=.985,bottom=.10,top=.86,wspace=.25,hspace=.34)
    save(fig,'fig_p3_c52_rp2_training_convergence')

def save(fig,stem):
    fig.savefig(OUT/(stem+'.png'),dpi=600,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(stem+'.svg'),format='svg',bbox_inches='tight',facecolor='white')
    plt.close(fig)

def main():
    all_sup=[]; all_ppo=[]; errors=[]
    for seed in SEEDS:
        sup,ppo,checks=load_seed(seed); all_sup.extend(sup); all_ppo.extend(ppo); errors.extend([f'seed {seed}: {x}' for x in checks])
    write_csvs(all_sup,all_ppo); plot(all_sup,all_ppo)
    report={'seeds':SEEDS,'supervised_records_per_seed':{str(s):sum(r['seed']==s for r in all_sup) for s in SEEDS},'ppo_records_per_seed':{str(s):sum(r['seed']==s for r in all_ppo) for s in SEEDS},'ppo_update_range':'1..1000','supervised_epoch_range':'1..200','ppo_smoothing_window':31,'supervised_smoothing_window':11,'missing_or_invalid_records':errors,'formal_test_accessed':False,'reward_interpretation':'reward_mean is the training-batch reward computed from the logged proposal gains and sampled actions; it is not described as a fresh online environment rollout at every update.','heldout_validation_not_plotted_as_panel_c':'Panel (c) is supervised binary cross-entropy; heldout_validation.mean_J is retained only in ppo_metrics_raw.csv for traceability.'}
    (OUT/'P3_C52_RP2_TRAINING_CURVES_REPORT.md').write_text('# P3-C52-RP2训练收敛曲线修订报告\n\n本图件独立读取三个RP1延长训练日志，未修改训练程序、模型权重或RP1历史图件。监督损失使用全部200轮记录；PPO奖励、策略损失和熵使用全部1000次更新。彩色细线为真实原始曲线的可视化，彩色稍粗线为31次（监督损失为11轮）居中移动平均；均值黑线由三条平滑曲线逐点平均得到。没有插值或补齐缺失更新。\n\n注意：reward_mean是训练批次中由已有候选收益记录和采样动作计算的批次平均奖励，不表述为每次更新都重新执行环境获得的在线奖励。原始留出验证J仅保留在CSV追溯，不冒充监督损失或新的性能曲线。\n',encoding='utf8')
    (OUT/'data_integrity_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

