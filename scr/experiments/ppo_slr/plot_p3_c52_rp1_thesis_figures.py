"""P3-C52-RP1 figures from the genuine 3-seed extension records."""
from __future__ import annotations
import csv, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[3]
EXT = ROOT/'results/p3_c52_rp1_extended_training'
C50 = ROOT/'results/p3_c50_formal_comparison_150'
OUT = ROOT/'results/p3_c52_rp1_thesis_figures'; OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    'font.family':'serif', 'font.serif':['SimSun','Times New Roman','Microsoft YaHei','DejaVu Serif'],
    'axes.unicode_minus':False, 'svg.fonttype':'none', 'mathtext.fontset':'stix'
})
SEEDS = [48481, 48482, 48483]
SEED_COLORS = ['#9ecae1','#f2a6a6','#a1d99b']

def save(fig, stem):
    fig.savefig(OUT/(stem+'.png'), dpi=600, bbox_inches='tight', facecolor='white')
    fig.savefig(OUT/(stem+'.svg'), format='svg', bbox_inches='tight', facecolor='white')
    plt.close(fig)

def _logs(seed):
    return json.loads((EXT/f'seed_{seed}'/'training_log.json').read_text(encoding='utf8'))

def plot_training():
    logs = {s:_logs(s) for s in SEEDS}
    fig, axs = plt.subplots(2,2,figsize=(11,7.2), constrained_layout=True)
    specs = [
        ('reward_mean','(a) 平均训练奖励','平均奖励'),
        ('policy_loss','(b) Actor策略损失','策略损失'),
        ('validation_J','(c) 留出验证集平均综合目标J','平均综合目标值 J'),
        ('entropy','(d) 策略熵','策略熵'),
    ]
    series = {k:[] for k in ['reward_mean','policy_loss','validation_J','entropy']}
    xs = {s:[] for s in SEEDS}
    for s in SEEDS:
        ppo = [r for r in logs[s] if r.get('stage')=='ppo']
        ux = [int(r['update']) for r in ppo]
        xs[s] = ux
        series['reward_mean'].append([float(r.get('reward_mean',0.0)) for r in ppo])
        series['policy_loss'].append([sum(float(e['loss']) for e in r.get('epochs',[]))/max(1,len(r.get('epochs',[]))) for r in ppo])
        series['entropy'].append([sum(float(e['entropy']) for e in r.get('epochs',[]))/max(1,len(r.get('epochs',[]))) for r in ppo])
        v = {int(r['update']):float(r['heldout_validation']['mean_J']) for r in ppo if r.get('heldout_validation') and r['heldout_validation'].get('mean_J') is not None}
        series['validation_J'].append((sorted(v), [v[x] for x in sorted(v)]))
    axes = [axs[0,0],axs[0,1],axs[1,0],axs[1,1]]
    for key, title, ylabel in specs:
        ax = axes[['reward_mean','policy_loss','validation_J','entropy'].index(key)]
        if key == 'validation_J':
            for i,s in enumerate(SEEDS):
                x,y=series[key][i]; ax.plot(x,y,color=SEED_COLORS[i],lw=1.3,marker='o',ms=2.8,alpha=.9,label=f'seed={s}')
            x0=series[key][0][0]
            allx=sorted(set(v for x,y in series[key] for v in x)); mean=[]
            for x in allx:
                vals=[y[xs.index(x)] for xs,y in series[key] if x in xs]
                mean.append(sum(vals)/len(vals))
            ax.plot(allx,mean,color='#222222',lw=2.7,label='三种子均值')
        else:
            for i,s in enumerate(SEEDS):
                ax.plot(xs[s],series[key][i],color=SEED_COLORS[i],lw=1.0,alpha=.9,label=f'seed={s}')
            arr=series[key]; n=min(map(len,arr)); mean=[sum(arr[j][i] for j in range(3))/3 for i in range(n)]
            ax.plot(xs[SEEDS[0]][:n],mean,color='#222222',lw=2.5,label='三种子均值')
        ax.set_title(title,fontsize=12); ax.set_xlabel('PPO策略更新次数'); ax.set_ylabel(ylabel); ax.grid(True,alpha=.25); ax.spines[['top','right']].set_visible(False)
    handles, labels = axes[0].get_legend_handles_labels(); fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,1.015),ncol=4,frameon=False,fontsize=9)
    fig.suptitle('MB+PT统一策略延长训练收敛曲线（200轮监督预训练，1000次PPO更新）',fontsize=14,y=1.065)
    save(fig,'fig_p3_c52_rp1_training_convergence')
    return {'seeds':SEEDS,'supervised_epochs':200,'ppo_updates':1000,'validation_frequency':'update 1 and every 50 updates','source':str(EXT)}

def plot_comparison():
    p=C50/'PAPER_TABLE_4_7_MBPT_150.csv'; rows=list(csv.DictReader(p.open(encoding='utf-8-sig'))); rows=[r for r in rows if r['base_instance']!='ALL']; xs=[f'MK{i:02d}' for i in range(1,11)]
    cols={'RS':'#377eb8','Masked_DQN':'#ff7f00','IG':'#4daf4a','GR_HM_PPO':'#d62728'}; labels={'RS':'RS','Masked_DQN':'Masked DQN','IG':'IG','GR_HM_PPO':'GR-HM-PPO'}; marks={'RS':'o','Masked_DQN':'s','IG':'^','GR_HM_PPO':'D'}
    fig,ax=plt.subplots(figsize=(10,5.8))
    for k in cols: ax.plot(xs,[float(r[k]) for r in rows],label=labels[k],color=cols[k],marker=marks[k],lw=2.7 if k=='GR_HM_PPO' else 1.7,ms=5)
    overall=next(r for r in csv.DictReader(p.open(encoding='utf-8-sig')) if r['base_instance']=='ALL')
    text='总体均值\n'+'\n'.join(f'{labels[k]}：{float(overall[k]):.6f}' for k in cols)
    ax.text(.985,.97,text,transform=ax.transAxes,va='top',ha='right',fontsize=9,bbox=dict(boxstyle='round',fc='white',ec='#777',alpha=.95))
    ax.set_xlabel('测试算例'); ax.set_ylabel('平均综合目标值'); ax.grid(True,alpha=.25); ax.legend(ncol=4,loc='upper left',frameon=False); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); save(fig,'fig_p3_c52_rp1_algorithm_comparison')
    return {'source':str(p),'overall':{k:float(overall[k]) for k in cols}}

def op_key(o): return (int(o['job_id']),int(o['op_id']))

def plot_gantt():
    sid='p3c50_mk01_04_8913a8c9ca_MB_PT'; man=json.loads((C50/'formal_manifest_150.json').read_text(encoding='utf8'))['scenarios']; sc=next(x for x in man if x['scenario_id']==sid)
    rr=[json.loads(x) for x in (C50/'formal_results_600.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]; final=next(x for x in rr if x['scenario_id']==sid and x['method']=='GR_HM_PPO_C48_RP1')
    original=sc['original_schedule']; repaired=final['final_schedule']; event=sc['event']; mb=event['mb_event']; pt=event['pt_event']; detect=float(event['detect_time']); orig={op_key(o):o for o in original}; rep={op_key(o):o for o in repaired}; machines=list(range(1,7)); jobs=sorted({k[0] for k in orig}); ymap={m:5-(m-1) for m in machines}; cmap={j:plt.cm.tab10((j-1)%10) for j in jobs}
    fig,axs=plt.subplots(2,1,figsize=(14,9.2),sharex=True,constrained_layout=False,gridspec_kw={'hspace':.20}); max_t=max(max(float(o['end_time']) for o in repaired),float(mb['end_time']))+4
    ptkey=(int(pt['source_operation_key'][0]),int(pt['source_operation_key'][1]))
    def label_bar(ax,o,m,after,offset_index):
        k=op_key(o); x=float(o['start_time']); end=float(o['end_time']); w=end-x; old=orig.get(k,o); changed_m=after and int(o['machine_id'])!=int(old['machine_id']); changed_t=after and (x!=float(old['start_time']) or end!=float(old['end_time'])) and not changed_m; source=k==ptkey; frozen=(k==ptkey or float(old['end_time'])<=detect)
        fc=cmap[k[0]]; hatch='xx' if changed_m else ('//' if changed_t else None); ec='#b22222' if changed_m else ('#111' if (source or frozen) else '#444')
        # Keep the PT source's planned segment solid and hatch only the true
        # added interval, in both panels.
        planned=float(pt['planned_proc_time']) if source else None
        base_end=min(end, x+planned) if source else end
        ax.add_patch(Rectangle((x,ymap[m]-.34),base_end-x,.68,facecolor=fc,alpha=.80,hatch=hatch,edgecolor=ec,linewidth=1.2,zorder=3))
        if source and end > base_end + 1e-9:
            ax.add_patch(Rectangle((base_end,ymap[m]-.34),end-base_end,.68,facecolor=fc,alpha=.80,hatch='///',edgecolor='#111',linewidth=1.0,zorder=4))
        elif not source and base_end < end:
            ax.add_patch(Rectangle((base_end,ymap[m]-.34),end-base_end,.68,facecolor=fc,alpha=.80,hatch=hatch,edgecolor=ec,linewidth=1.2,zorder=3))
        txt=f'J{k[0]}-O{k[1]}'
        if w>=2.0: ax.text(x+w/2,ymap[m],txt,ha='center',va='center',fontsize=8.2,zorder=5)
        else:
            yoff=.42 + .16*(offset_index % 3)
            ax.annotate(txt,xy=(x+w/2,ymap[m]),xytext=(x+w/2+0.55,ymap[m]+yoff),fontsize=7.1,ha='left',va='bottom',arrowprops=dict(arrowstyle='-',lw=.55,color='#555',shrinkA=0,shrinkB=0))
        if source and not after:
            planned=float(pt['planned_proc_time']); actual=float(pt['actual_proc_time']); planned_end=x+planned
            if actual>planned:
                ax.add_patch(Rectangle((planned_end,ymap[m]-.34),actual-planned,.68,facecolor='none',hatch='///',edgecolor='#111',linewidth=.9,zorder=4))
            ax.annotate(f'PT planned {planned:g}, actual {actual:g}, +{actual-planned:g}',xy=(x+actual/2,ymap[m]-.34),xytext=(x+actual/2,ymap[m]-.65),fontsize=8,color='#7f0000',ha='center',arrowprops=dict(arrowstyle='-',lw=.6,color='#7f0000'))
        return 1 if (after and (changed_m or changed_t)) else 0
    def draw(ax,schedule,after):
        n_changed=0
        counters={m:0 for m in machines}
        for o in schedule:
            m=int(o['machine_id']); n_changed += label_bar(ax,o,m,after,counters[m]); counters[m]+=1
        # MB window is confined to the actual failed machine row.
        ax.add_patch(Rectangle((float(mb['start_time']),ymap[int(mb['machine_id'])]-.39),float(mb['end_time'])-float(mb['start_time']),.78,facecolor='#d62728',alpha=.17,edgecolor='#b22222',linewidth=1.0,zorder=1))
        ax.axvline(detect,color='#b22222',ls='--',lw=1.2,zorder=2); ax.text(detect,max(ymap.values())+.55,f'检测时刻 t={detect:g}',color='#8b0000',fontsize=10,ha='center')
        ax.set_yticks([ymap[m] for m in machines]); ax.set_yticklabels([f'M{m}' for m in machines],fontsize=10); ax.set_ylim(-.8,5.8); ax.set_xlim(-1,max_t); ax.grid(axis='x',alpha=.22); return n_changed
    draw(axs[0],original,False); changed=draw(axs[1],repaired,True)
    axs[0].set_title('(a) 初始调度及 MB+PT 复合扰动',fontsize=13,pad=10); axs[1].set_title(f'(b) GR-HM-PPO 局部重调度结果（J={float(final["J"]):.3f}，实际调整工序数={changed}）',fontsize=13,pad=10); axs[1].set_xlabel('时间',fontsize=11)
    # Put only compact metadata outside the data region.
    fig.text(.01,.995,f'场景：{sid}；故障机器：M{mb["machine_id"]}，故障区间 [{mb["start_time"]},{mb["end_time"]}]；PT源：J{ptkey[0]}-O{ptkey[1]}，rho={pt["rho"]}',ha='left',va='top',fontsize=9)
    handles=[Patch(facecolor='white',edgecolor='#111',hatch='//',label='PT源/延长区间'),Patch(facecolor='white',edgecolor='#111',hatch='//',label='时间调整'),Patch(facecolor='white',edgecolor='#b22222',hatch='xx',label='机器改派'),Patch(facecolor='white',edgecolor='#111',label='冻结/未调整'),Patch(facecolor='#d62728',alpha=.17,edgecolor='#b22222',label='MB故障窗口')]
    fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.005),ncol=5,frameon=False,fontsize=9); fig.subplots_adjust(left=.07,right=.985,top=.96,bottom=.11)
    save(fig,'fig_p3_c52_rp1_composite_gantt')
    return {'scenario_id':sid,'method':'GR_HM_PPO_C48_RP1','J':final['J'],'feasible':final['feasible'],'adjusted_operation_count':changed,'source_manifest':str(C50/'formal_manifest_150.json'),'source_results':str(C50/'formal_results_600.jsonl')}

def main():
    meta={'training':plot_training(),'comparison':plot_comparison(),'gantt':plot_gantt(),'experimental_version':'P3-C52-RP1 extended training / C50 formal data','formal_test_accessed':False,'notes':'The original C48-RP1 50-update checkpoint is retained; these figures use the independent 3-seed extension.'}
    (OUT/'figure_sources.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'P3_C52_RP1_THESIS_FIGURES_REPORT.md').write_text('# P3-C52-RP1论文图专项修订报告\n\n- 收敛图：三个种子48481/48482/48483的真实200轮监督预训练和1000次PPO更新；验证J仅在记录的检查点绘制。\n- 算法图：直接读取C50 `PAPER_TABLE_4_7_MBPT_150.csv`，未混入旧MB-only结果。\n- 甘特图：直接读取C50冻结场景及真实GR-HM-PPO final_schedule；MB窗口只绘制在故障机器通道，PT延长和调整状态使用独立纹理。\n- 原C48-RP1 50-update checkpoint及历史图件保留不覆盖。\n',encoding='utf8')
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

