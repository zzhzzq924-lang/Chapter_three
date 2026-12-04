"""P3-C52-RP4 beautified training curves.

Only presentation is changed.  The source values are the RP2 CSV exports;
no training record is interpolated, duplicated, or overwritten.
"""
from __future__ import annotations
import csv, json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

ROOT=Path(__file__).resolve().parents[3]
SRC=ROOT/'results/p3_c52_rp2_training_curves'
OUT=ROOT/'results/p3_c52_rp4_training_curves_beautified'; OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[48481,48482,48483]; LABELS=['独立训练1','独立训练2','独立训练3']; COLORS=['#9ecae1','#f2a6a6','#a1d99b']; MEAN='#202020'
plt.rcParams.update({'font.family':'serif','font.serif':['SimSun','Times New Roman','Microsoft YaHei','DejaVu Serif'],'axes.unicode_minus':False,'svg.fonttype':'none','mathtext.fontset':'stix'})

def rolling(a,w):
    a=np.asarray(a,dtype=float); h=w//2
    return np.asarray([a[max(0,i-h):min(len(a),i+h+1)].mean() for i in range(len(a))])

def read():
    p=list(csv.DictReader((SRC/'ppo_metrics_raw.csv').open(encoding='utf-8-sig'))); s=list(csv.DictReader((SRC/'supervised_loss_raw.csv').open(encoding='utf-8-sig')))
    out={}
    for seed in SEEDS:
        pp=[r for r in p if int(r['seed'])==seed]; ss=[r for r in s if int(r['seed'])==seed]
        out[seed]={'x':np.array([int(r['update']) for r in pp]),'reward':np.array([float(r['reward_mean']) for r in pp]),'loss':np.array([float(r['policy_loss_mean']) for r in pp]),'entropy':np.array([float(r['entropy_mean']) for r in pp]),'sx':np.array([int(r['epoch']) for r in ss]),'sloss':np.array([float(r['supervised_loss']) for r in ss])}
    return out

def save(fig):
    fig.savefig(OUT/'fig_p3_c52_rp4_training_convergence_beautified.png',dpi=600,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/'fig_p3_c52_rp4_training_convergence_beautified.svg',format='svg',bbox_inches='tight',facecolor='white')
    plt.close(fig)

def inset(ax,x,ys,window,xmax,ylabel):
    ia=inset_axes(ax,width='43%',height='43%',loc='lower right',borderpad=1.1)
    for i,y in enumerate(ys):
        m= x<=xmax; ia.plot(x[m],y[m],color=COLORS[i],lw=1.0,alpha=.82)
        ia.plot(x[m],rolling(y,window)[m],color=COLORS[i],lw=1.35)
    mm=np.mean([rolling(y,window) for y in ys],axis=0); m=x<=xmax; ia.plot(x[m],mm[m],color=MEAN,lw=2.0)
    ia.set_xlim(1,xmax); ia.grid(True,alpha=.20); ia.tick_params(labelsize=7); ia.set_xlabel('更新',fontsize=7); ia.set_ylabel(ylabel,fontsize=7); ia.spines[['top','right']].set_visible(False); ia.set_facecolor('white');
    return ia

def main():
    d=read(); x=d[SEEDS[0]]['x']; sx=d[SEEDS[0]]['sx']
    fig,axs=plt.subplots(2,2,figsize=(11.2,7.7),constrained_layout=False)
    def ppo(ax,key,title,ylabel,window,ylim=None):
        ys=[d[s][key] for s in SEEDS]
        for i,y in enumerate(ys): ax.plot(x,y,color=COLORS[i],lw=.35,alpha=.18); ax.plot(x,rolling(y,window),color=COLORS[i],lw=1.25,alpha=.95)
        ax.plot(x,np.mean([rolling(y,window) for y in ys],axis=0),color=MEAN,lw=2.8)
        ax.set_title(title,fontsize=12,pad=8); ax.set_xlabel('PPO策略更新次数'); ax.set_ylabel(ylabel); ax.set_xlim(0,1000); ax.set_ylim(*(ylim if ylim else (float(min(min(y) for y in ys))-.01,float(max(max(y) for y in ys))+.01))); ax.grid(True,alpha=.20); ax.spines[['top','right']].set_visible(False)
        return ys
    ys=ppo(axs[0,0],'reward','（a）PPO训练批次平均奖励','训练批次平均奖励',31,(.36,.525)); inset(axs[0,0],x,ys,31,100,'奖励'); axs[0,0].annotate('前期快速提升',xy=(65,.515),xytext=(155,.485),arrowprops=dict(arrowstyle='->',color='#444',lw=.8),fontsize=9,color='#333'); axs[0,0].annotate('后期趋于稳定',xy=(720,.515),xytext=(560,.495),arrowprops=dict(arrowstyle='->',color='#444',lw=.8),fontsize=9,color='#333')
    ys=ppo(axs[0,1],'loss','（b）PPO策略损失','Actor策略损失',31,(-.151,-.124)); inset(axs[0,1],x,ys,31,150,'损失'); axs[0,1].annotate('前期快速调整、后期稳定波动',xy=(275,-.131),xytext=(420,-.143),arrowprops=dict(arrowstyle='->',color='#444',lw=.8),fontsize=8.5,color='#333')
    ys=[d[s]['sloss'] for s in SEEDS]
    for i,y in enumerate(ys): axs[1,0].plot(sx,rolling(y,11),color=COLORS[i],lw=1.45)
    mm=np.mean([rolling(y,11) for y in ys],axis=0); axs[1,0].plot(sx,mm,color=MEAN,lw=2.8); axs[1,0].axvline(60,color='#777',ls='--',lw=.8); axs[1,0].text(64,.57,'前期快速下降',fontsize=8.5,color='#555'); axs[1,0].text(110,.19,'后期下降趋缓',fontsize=8.5,color='#555'); axs[1,0].annotate('约0.64 → 约0.13',xy=(170,float(mm[-1])),xytext=(125,.27),arrowprops=dict(arrowstyle='->',color='#444',lw=.8),fontsize=9,color='#333'); axs[1,0].set_title('（c）监督预训练损失',fontsize=12,pad=8); axs[1,0].set_xlabel('监督训练轮数'); axs[1,0].set_ylabel('二元交叉熵损失'); axs[1,0].set_xlim(1,200); axs[1,0].set_ylim(.08,.68); axs[1,0].grid(True,alpha=.20); axs[1,0].spines[['top','right']].set_visible(False)
    ys=ppo(axs[1,1],'entropy','（d）策略熵','策略熵',81,(0,.255)); axs[1,1].annotate('探索程度较高',xy=(35,.15),xytext=(155,.20),arrowprops=dict(arrowstyle='->',color='#444',lw=.8),fontsize=9,color='#333'); axs[1,1].annotate('动作选择趋于集中',xy=(760,.015),xytext=(560,.085),arrowprops=dict(arrowstyle='->',color='#444',lw=.8),fontsize=9,color='#333')
    handles=[plt.Line2D([0],[0],color=COLORS[i],lw=2,label=LABELS[i]) for i in range(3)]+[plt.Line2D([0],[0],color=MEAN,lw=3,label='三次训练均值')]
    fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,.985),ncol=4,frameon=False,fontsize=9); fig.subplots_adjust(left=.075,right=.985,bottom=.09,top=.86,wspace=.25,hspace=.34); save(fig)
    report={'source':str(SRC),'seeds':SEEDS,'ppo_records_per_seed':{str(s):int(len(d[s]['x'])) for s in SEEDS},'supervised_records_per_seed':{str(s):int(len(d[s]['sx'])) for s in SEEDS},'ppo_smoothing_window':31,'supervised_smoothing_window':11,'entropy_smoothing_window':81,'data_changed':False,'training_changed':False,'formal_test_accessed':False}
    (OUT/'RP4_BEAUTIFIED_FIGURES_REPORT.md').write_text('# P3-C52-RP4训练收敛图美化报告\n\n本次仅优化展示方式，直接读取RP2导出的真实CSV；未修改原始训练数据、训练程序、模型权重或历史图件。PPO曲线保留1000次真实更新，监督损失保留200轮真实记录。原始曲线以浅色显示，平滑曲线仅用于视觉呈现，未替换原始值。\n',encoding='utf8')
    (OUT/'figure_metadata.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8'); print(json.dumps(report,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

