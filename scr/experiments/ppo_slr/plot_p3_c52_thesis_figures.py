"""P3-C52 thesis figures from frozen C48/C50 records only."""
from __future__ import annotations
import csv, json, hashlib
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'results/p3_c52_thesis_figures'; OUT.mkdir(parents=True,exist_ok=True)
C48=ROOT/'results/p3_c48_rp1_leak_free'; C50=ROOT/'results/p3_c50_formal_comparison_150'
plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','SimSun','DejaVu Serif'],'axes.unicode_minus':False,'svg.fonttype':'none'})

def save(fig,stem):
    fig.savefig(OUT/(stem+'.png'),dpi=600,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(stem+'.svg'),format='svg',bbox_inches='tight',facecolor='white')
    plt.close(fig)

def plot_training():
    log=json.loads((C48/'training_log.json').read_text(encoding='utf8')); sup=[x for x in log if x.get('stage')=='supervised']; ppo=[x for x in log if x.get('stage')=='ppo']
    updates=[x['update'] for x in ppo]; reward=[x.get('reward_mean') for x in ppo]; pol=[sum(y['loss'] for y in x.get('epochs',[]))/len(x.get('epochs',[])) for x in ppo]; ent=[sum(y['entropy'] for y in x.get('epochs',[]))/len(x.get('epochs',[])) for x in ppo]
    fig,axs=plt.subplots(2,2,figsize=(10,7.2),constrained_layout=True)
    # PPO has 50 recorded updates.  Use the real points and a short moving mean;
    # do not extrapolate to 600/1000 updates.
    def ppo_panel(ax, xs, ys, color, title, ylabel):
        ax.plot(xs,ys,color=color,marker='o',ms=2.2,lw=.8,alpha=.45)
        if len(ys)>=5:
            w=5; sm=[sum(ys[max(0,i-w+1):i+1])/len(ys[max(0,i-w+1):i+1]) for i in range(len(ys))]
            ax.plot(xs,sm,color=color,lw=1.6,label='5次移动均值')
            ax.legend(['5-update moving mean'],frameon=False,fontsize=7,loc='best')
        ax.set_title(title); ax.set_xlabel('PPO更新次数'); ax.set_ylabel(ylabel)
    ppo_panel(axs[0,0],updates,reward,'#1f77b4','(a) PPO mean reward','Mean reward')
    ppo_panel(axs[0,1],updates,pol,'#d62728','(b) PPO policy loss','Policy loss')
    # Supervised log contains only four checkpoints (1/50/100/200); markers only
    # are used so the graphic does not imply unrecorded intermediate epochs.
    se=[x['epoch'] for x in sup]; sl=[x['loss'] for x in sup]
    axs[1,0].scatter(se,sl,color='#2ca02c',s=32,zorder=3,label='真实检查点')
    for x,y in zip(se,sl): axs[1,0].annotate(f'{x}',(x,y),xytext=(0,5),textcoords='offset points',ha='center',fontsize=7)
    axs[1,0].set_title('(c) supervised pre-training loss (recorded checkpoints)'); axs[1,0].set_xlabel('Supervised epoch'); axs[1,0].set_ylabel('Binary cross-entropy'); axs[1,0].legend(frameon=False,fontsize=7)
    ppo_panel(axs[1,1],updates,ent,'#9467bd','(d) policy entropy','Entropy')
    for ax in axs.flat: ax.grid(True,alpha=.25); ax.spines[['top','right']].set_visible(False)
    fig.suptitle('C48-RP1 MB+PT unified policy: recorded training (one seed; 50 PPO updates)',fontsize=13)
    save(fig,'fig_p3_c52_training_convergence')
    return {'supervised_points':len(sup),'ppo_updates':len(ppo),'critic_curve':False,'source':str(C48/'training_log.json')}

def plot_comparison():
    p=C50/'PAPER_TABLE_4_7_MBPT_150.csv'; rows=list(csv.DictReader(p.open(encoding='utf-8-sig'))); rows=[r for r in rows if r['base_instance']!='ALL']; xs=[f"MK{i:02d}" for i in range(1,11)]
    cols={'RS':'#1f77b4','Masked_DQN':'#ff7f0e','IG':'#2ca02c','GR_HM_PPO':'#d62728'}; labels={'RS':'RS','Masked_DQN':'Masked DQN','IG':'IG','GR_HM_PPO':'GR-HM-PPO'}; markers={'RS':'o','Masked_DQN':'s','IG':'^','GR_HM_PPO':'D'}
    fig,ax=plt.subplots(figsize=(10,5.8));
    for k in cols:
        ax.plot(xs,[float(r[k]) for r in rows],label=labels[k],color=cols[k],marker=markers[k],lw=2.4 if k=='GR_HM_PPO' else 1.7,ms=5)
    overall=next(r for r in csv.DictReader(p.open(encoding='utf-8-sig')) if r['base_instance']=='ALL')
    text='Overall mean\n'+'\n'.join(f'{labels[k]}: {float(overall[k]):.6f}' for k in cols)
    ax.text(.53,.97,text,transform=ax.transAxes,va='top',ha='left',fontsize=9,bbox=dict(boxstyle='round',fc='white',ec='#666',alpha=.92))
    ax.set_title('Composite MB+PT: algorithm comparison (C50 formal scenarios)',fontsize=13); ax.set_xlabel('Benchmark instance'); ax.set_ylabel('Mean composite objective J'); ax.grid(True,alpha=.25); ax.legend(ncol=4,loc='upper left'); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); save(fig,'fig_p3_c52_algorithm_comparison')
    return {'source':str(p),'overall':{k:float(overall[k]) for k in cols}}

def op_key(o): return (int(o['job_id']),int(o['op_id']))
def plot_gantt():
    sid='p3c50_mk01_04_8913a8c9ca_MB_PT'; man=json.loads((C50/'formal_manifest_150.json').read_text(encoding='utf8'))['scenarios']; sc=next(x for x in man if x['scenario_id']==sid); rr=[json.loads(x) for x in (C50/'formal_results_600.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]; final=next(x for x in rr if x['scenario_id']==sid and x['method']=='GR_HM_PPO_C48_RP1'); original=sc['original_schedule']; repaired=final['final_schedule']; event=sc['event']; mb=event['mb_event']; pt=event['pt_event']; detect=float(event['detect_time']); orig={op_key(o):o for o in original}; rep={op_key(o):o for o in repaired}; jobs=sorted({k[0] for k in orig}); machines=sorted({int(o['machine_id']) for o in original}|{int(o['machine_id']) for o in repaired}); colors=plt.cm.tab10
    fig,axs=plt.subplots(2,1,figsize=(14,8.6),sharex=True,constrained_layout=True); max_t=max(max(float(o['end_time']) for o in repaired),float(mb['end_time']))+3; ymap={m:i for i,m in enumerate(machines)}
    def draw(ax,schedule,after=False):
        for j in jobs:
            for o in [x for x in schedule if int(x['job_id'])==j]:
                k=op_key(o); x=float(o['start_time']); w=float(o['end_time'])-x; m=int(o['machine_id']); old=orig.get(k,o); source=(k==(int(pt['source_operation_key'][0]),int(pt['source_operation_key'][1]))); changed_m=after and int(o['machine_id'])!=int(old['machine_id']); changed_t=after and (x!=float(old['start_time']) or float(o['end_time'])!=float(old['end_time'])) and not changed_m; frozen=(k==(int(pt['source_operation_key'][0]),int(pt['source_operation_key'][1]))) or (float(old['end_time'])<=detect)
                hatch='//' if source else ('xx' if changed_m else ('..' if changed_t else None)); edge='#111' if frozen else ('#b22222' if changed_m else ('#1f4e79' if changed_t else '#555')); lw=1.25 if (frozen or changed_m or changed_t) else .65
                ax.add_patch(Rectangle((x,ymap[m]-.30),w,.60,facecolor=colors((j-1)%10),alpha=.78,hatch=hatch,edgecolor=edge,linewidth=lw))
                if w >= 1.4:
                    ax.text(x+w/2,ymap[m],f'J{j}-O{k[1]}',ha='center',va='center',fontsize=5.5,color='black')
                if source:
                    planned=float(pt['planned_proc_time']); actual=float(pt['actual_proc_time']); ax.text(x+actual/2,ymap[m]-.43,f'PT: {planned:g}→{actual:g} (+{actual-planned:g})',ha='center',va='top',fontsize=6,color='#7f0000')
        ax.axvspan(float(mb['start_time']),float(mb['end_time']),color='#d62728',alpha=.13); ax.axvline(detect,color='#b22222',ls='--',lw=1.1); ax.text(detect+.35,len(machines)-.18,f'Detection t={detect:g}',color='#8b0000',fontsize=8)
        ax.set_yticks(range(len(machines))); ax.set_yticklabels([f'M{m}' for m in machines]); ax.set_ylim(-.7,len(machines)-.3); ax.grid(axis='x',alpha=.2)
    draw(axs[0],original,False); axs[0].set_title('(a) Original schedule and composite MB+PT disturbance'); draw(axs[1],repaired,True); axs[1].set_title(f'(b) GR-HM-PPO rescheduling result (J={float(final["J"]):.3f}, feasible={final["feasible"]})'); axs[1].set_xlabel('Time'); axs[0].text(.015,.96,f'{sid}\nMB: M{mb["machine_id"]} [{mb["start_time"]},{mb["end_time"]}]\nPT: J{pt["source_operation_key"][0]}-O{pt["source_operation_key"][1]}, rho={pt["rho"]}',transform=axs[0].transAxes,ha='left',va='top',fontsize=7.5,bbox=dict(fc='white',alpha=.88,ec='#888'))
    handles=[Patch(facecolor='white',edgecolor='#111',hatch='//',label='PT locked'),Patch(facecolor='white',edgecolor='#b22222',hatch='xx',label='Machine change'),Patch(facecolor='white',edgecolor='#1f4e79',hatch='..',label='Time shift'),Patch(facecolor='white',edgecolor='#111',label='Frozen'),Patch(facecolor='#d62728',alpha=.13,label='MB window')]; fig.subplots_adjust(bottom=.14); fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.5,.015),ncol=3,frameon=False,fontsize=9); fig.suptitle('Composite MB+PT local rescheduling: real trajectory',fontsize=13); save(fig,'fig_p3_c52_composite_gantt'); return {'scenario_id':sid,'method':'GR_HM_PPO_C48_RP1','event':event,'J':final['J'],'feasible':final['feasible'],'source_manifest':str(C50/'formal_manifest_150.json'),'source_results':str(C50/'formal_results_600.jsonl')}

def main():
    meta={'training':plot_training(),'comparison':plot_comparison(),'gantt':plot_gantt(),'experimental_version':'C50 formal MB+PT / C48-RP1','notes':'Figures are derived from frozen local records; no training or model modification performed.'}
    (OUT/'figure_sources.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'P3_C52_THESIS_FIGURES_REPORT.md').write_text('# P3-C52 论文图更新报告\n\n三张图均由冻结C48/C50真实记录生成，未重新训练、未修改算法。\n\n- 收敛图：C48-RP1 `training_log.json`，单一真实训练种子；无Critic曲线。\n- 算法对比图：C50 `PAPER_TABLE_4_7_MBPT_150.csv`，仅RS、Masked DQN、IG、GR-HM-PPO。\n- 甘特图：场景 `p3c50_mk01_04_8913a8c9ca_MB_PT` 的manifest和GR-HM-PPO真实final_schedule，耦合标签为composite-coupled，物理可行。\n\n输出PNG为600 DPI，SVG设置为纯矢量文本/图元。原有论文图片及实验结果未覆盖。此前正式实验审计状态仍以C50报告为准，本图件不将阶段结果表述为新的审计结论。\n',encoding='utf8')
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

