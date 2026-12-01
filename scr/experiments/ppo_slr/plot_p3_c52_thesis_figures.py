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
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['SimSun','Microsoft YaHei','Arial Unicode MS'],'axes.unicode_minus':False,'svg.fonttype':'none'})

def save(fig,stem):
    fig.savefig(OUT/(stem+'.png'),dpi=600,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/(stem+'.svg'),format='svg',bbox_inches='tight',facecolor='white')
    plt.close(fig)

def plot_training():
    log=json.loads((C48/'training_log.json').read_text(encoding='utf8')); sup=[x for x in log if x.get('stage')=='supervised']; ppo=[x for x in log if x.get('stage')=='ppo']
    updates=[x['update'] for x in ppo]; reward=[x.get('reward_mean') for x in ppo]; pol=[sum(y['loss'] for y in x.get('epochs',[]))/len(x.get('epochs',[])) for x in ppo]; ent=[sum(y['entropy'] for y in x.get('epochs',[]))/len(x.get('epochs',[])) for x in ppo]
    fig,axs=plt.subplots(2,2,figsize=(10,7.2),constrained_layout=True)
    axs[0,0].plot(updates,reward,color='#1f77b4',marker='o',ms=2,lw=1.1); axs[0,0].set_title('(a) PPO平均奖励'); axs[0,0].set_xlabel('PPO更新次数'); axs[0,0].set_ylabel('平均奖励')
    axs[0,1].plot(updates,pol,color='#d62728',marker='o',ms=2,lw=1.1); axs[0,1].set_title('(b) PPO策略损失'); axs[0,1].set_xlabel('PPO更新次数'); axs[0,1].set_ylabel('策略损失')
    axs[1,0].plot([x['epoch'] for x in sup],[x['loss'] for x in sup],color='#2ca02c',marker='o',lw=1.4); axs[1,0].set_title('(c) 监督预训练损失'); axs[1,0].set_xlabel('监督训练轮次'); axs[1,0].set_ylabel('二元交叉熵损失')
    axs[1,1].plot(updates,ent,color='#9467bd',marker='o',ms=2,lw=1.1); axs[1,1].set_title('(d) 策略熵'); axs[1,1].set_xlabel('PPO更新次数'); axs[1,1].set_ylabel('熵')
    for ax in axs.flat: ax.grid(True,alpha=.25); ax.spines[['top','right']].set_visible(False)
    fig.suptitle('C48-RP1 MB+PT统一策略真实训练记录（单一训练种子）',fontsize=14)
    save(fig,'fig_p3_c52_training_convergence')
    return {'supervised_points':len(sup),'ppo_updates':len(ppo),'critic_curve':False,'source':str(C48/'training_log.json')}

def plot_comparison():
    p=C50/'PAPER_TABLE_4_7_MBPT_150.csv'; rows=list(csv.DictReader(p.open(encoding='utf-8-sig'))); rows=[r for r in rows if r['base_instance']!='ALL']; xs=[f"MK{i:02d}" for i in range(1,11)]
    cols={'RS':'#1f77b4','Masked_DQN':'#ff7f0e','IG':'#2ca02c','GR_HM_PPO':'#d62728'}; labels={'RS':'RS','Masked_DQN':'Masked DQN','IG':'IG','GR_HM_PPO':'GR-HM-PPO'}; markers={'RS':'o','Masked_DQN':'s','IG':'^','GR_HM_PPO':'D'}
    fig,ax=plt.subplots(figsize=(10,5.8));
    for k in cols:
        ax.plot(xs,[float(r[k]) for r in rows],label=labels[k],color=cols[k],marker=markers[k],lw=2.4 if k=='GR_HM_PPO' else 1.7,ms=5)
    overall=next(r for r in csv.DictReader(p.open(encoding='utf-8-sig')) if r['base_instance']=='ALL')
    text='总体均值\n'+'\n'.join(f'{labels[k]}: {float(overall[k]):.6f}' for k in cols)
    ax.text(.53,.97,text,transform=ax.transAxes,va='top',ha='left',fontsize=9,bbox=dict(boxstyle='round',fc='white',ec='#666',alpha=.92))
    ax.set_title('MB+PT复合扰动下不同算法综合目标对比（C50正式场景）',fontsize=13); ax.set_xlabel('测试算例'); ax.set_ylabel('平均综合目标值 J'); ax.grid(True,alpha=.25); ax.legend(ncol=4,loc='upper left'); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); save(fig,'fig_p3_c52_algorithm_comparison')
    return {'source':str(p),'overall':{k:float(overall[k]) for k in cols}}

def op_key(o): return (int(o['job_id']),int(o['op_id']))
def plot_gantt():
    sid='p3c50_mk01_04_8913a8c9ca_MB_PT'; man=json.loads((C50/'formal_manifest_150.json').read_text(encoding='utf8'))['scenarios']; sc=next(x for x in man if x['scenario_id']==sid); rr=[json.loads(x) for x in (C50/'formal_results_600.jsonl').read_text(encoding='utf8').splitlines() if x.strip()]; final=next(x for x in rr if x['scenario_id']==sid and x['method']=='GR_HM_PPO_C48_RP1'); original=sc['original_schedule']; repaired=final['final_schedule']; event=sc['event']; mb=event['mb_event']; pt=event['pt_event']; detect=float(event['detect_time']); orig={op_key(o):o for o in original}; rep={op_key(o):o for o in repaired}; jobs=sorted({k[0] for k in orig}); machines=sorted({int(o['machine_id']) for o in original}|{int(o['machine_id']) for o in repaired}); colors=plt.cm.tab10
    fig,axs=plt.subplots(2,1,figsize=(13,8),sharex=True,constrained_layout=True); max_t=max(max(float(o['end_time']) for o in repaired),float(mb['end_time']))+3; ymap={m:i for i,m in enumerate(machines)}
    def draw(ax,schedule,after=False):
        for j in jobs:
            for o in [x for x in schedule if int(x['job_id'])==j]:
                k=op_key(o); x=float(o['start_time']); w=float(o['end_time'])-x; m=int(o['machine_id']); old=orig.get(k,o); source=(k==(int(pt['source_operation_key'][0]),int(pt['source_operation_key'][1]))); changed_m=after and int(o['machine_id'])!=int(old['machine_id']); changed_t=after and (x!=float(old['start_time']) or float(o['end_time'])!=float(old['end_time'])) and not changed_m; frozen=(k==(int(pt['source_operation_key'][0]),int(pt['source_operation_key'][1]))) or (float(old['end_time'])<=detect)
                hatch='//' if source else ('xx' if changed_m else ('..' if changed_t else None)); edge='#222' if frozen else ('#c0392b' if changed_m else '#555'); lw=1.2 if frozen else .7
                ax.add_patch(Rectangle((x,ymap[m]-.32),w,.64,facecolor=colors((j-1)%10),alpha=.82,hatch=hatch,edgecolor=edge,linewidth=lw))
                ax.text(x+w/2,ymap[m],f'J{j}-O{k[1]}',ha='center',va='center',fontsize=5,color='black')
                if source:
                    planned=float(pt['planned_proc_time']); actual=float(pt['actual_proc_time']); ax.text(x+actual/2,ymap[m]-.43,f'PT: {planned:g}→{actual:g} (+{actual-planned:g})',ha='center',va='top',fontsize=6,color='#7f0000')
        ax.axvspan(float(mb['start_time']),float(mb['end_time']),color='red',alpha=.16); ax.axvline(detect,color='red',ls='--',lw=1); ax.text(detect+.4,len(machines)-.2,f'检测 t={detect:g}',color='red',fontsize=8)
        ax.set_yticks(range(len(machines))); ax.set_yticklabels([f'M{m}' for m in machines]); ax.set_ylim(-.7,len(machines)-.3); ax.grid(axis='x',alpha=.2)
    draw(axs[0],original,False); axs[0].set_title('(a) 原始调度与MB+PT复合扰动'); draw(axs[1],repaired,True); axs[1].set_title(f'(b) GR-HM-PPO重调度结果（J={float(final["J"]):.3f}，可行={final["feasible"]}）'); axs[1].set_xlabel('时间'); axs[0].text(.99,.96,f'场景：{sid}\nMB：M{mb["machine_id"]} [{mb["start_time"]},{mb["end_time"]}]\nPT：J{pt["source_operation_key"][0]}-O{pt["source_operation_key"][1]}，ρ={pt["rho"]}',transform=axs[0].transAxes,ha='right',va='top',fontsize=8,bbox=dict(fc='white',alpha=.8,ec='#888'))
    handles=[Patch(facecolor='white',edgecolor='#222',hatch='//',label='PT异常源/锁定'),Patch(facecolor='white',edgecolor='#c0392b',hatch='xx',label='机器改派'),Patch(facecolor='white',edgecolor='#555',hatch='..',label='时间调整'),Patch(facecolor='white',edgecolor='#222',label='冻结/未调整'),Patch(facecolor='red',alpha=.16,label='MB故障窗口')]; fig.legend(handles=handles,loc='lower center',ncol=5,frameon=False); fig.suptitle('MB+PT复合扰动局部重调度真实轨迹',fontsize=14); save(fig,'fig_p3_c52_composite_gantt'); return {'scenario_id':sid,'method':'GR_HM_PPO_C48_RP1','event':event,'J':final['J'],'feasible':final['feasible'],'source_manifest':str(C50/'formal_manifest_150.json'),'source_results':str(C50/'formal_results_600.jsonl')}

def main():
    meta={'training':plot_training(),'comparison':plot_comparison(),'gantt':plot_gantt(),'experimental_version':'C50 formal MB+PT / C48-RP1','notes':'Figures are derived from frozen local records; no training or model modification performed.'}
    (OUT/'figure_sources.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    (OUT/'P3_C52_THESIS_FIGURES_REPORT.md').write_text('# P3-C52 论文图更新报告\n\n三张图均由冻结C48/C50真实记录生成，未重新训练、未修改算法。\n\n- 收敛图：C48-RP1 `training_log.json`，单一真实训练种子；无Critic曲线。\n- 算法对比图：C50 `PAPER_TABLE_4_7_MBPT_150.csv`，仅RS、Masked DQN、IG、GR-HM-PPO。\n- 甘特图：场景 `p3c50_mk01_04_8913a8c9ca_MB_PT` 的manifest和GR-HM-PPO真实final_schedule，耦合标签为composite-coupled，物理可行。\n\n输出PNG为600 DPI，SVG设置为纯矢量文本/图元。原有论文图片及实验结果未覆盖。此前正式实验审计状态仍以C50报告为准，本图件不将阶段结果表述为新的审计结论。\n',encoding='utf8')
    print(json.dumps(meta,ensure_ascii=False,indent=2))
if __name__=='__main__': main()

