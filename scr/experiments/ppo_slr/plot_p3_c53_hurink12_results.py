"""Plot C53 Hurink 12-instance formal results (only after real JSONL exists)."""
from __future__ import annotations
import json, csv, sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'results/p3_c53_hurink12_mbpt'
COLORS={'IG':'#7f7f7f','RS':'#1f77b4','Masked_DQN':'#ff7f0e','GR_HM_PPO':'#d62728'}
LABELS={'IG':'IG','RS':'RS','Masked_DQN':'Masked DQN','GR_HM_PPO':'GR-HM-PPO'}
def rows(): return [json.loads(x) for x in (OUT/'formal_results.jsonl').read_text(encoding='utf-8').splitlines() if x.strip()]
def _schedule_plot(ax, schedule, max_machine, title, event, job_colors, changed=None):
    """Draw one real schedule; all rectangles come from the stored episode record."""
    for m in range(1, max_machine + 1):
        ax.axhline(m - .5, color='#e6e6e6', lw=.55, zorder=0)
    for row in schedule:
        st, en = float(row.get('start_time', 0)), float(row.get('end_time', 0))
        if en <= st: continue
        job = int(row.get('job_id', 0)); op = int(row.get('op_id', 0)); mach = int(row.get('machine_id', 1))
        face = job_colors[job % len(job_colors)]
        hatch = ''
        if changed and (job, op) in changed: hatch = '///'
        ax.barh(mach, en-st, left=st, height=.62, color=face, edgecolor='black', lw=.55, hatch=hatch, zorder=2)
        label=f'J{job}-O{op}'
        if en-st >= 8: ax.text(st+(en-st)/2, mach, label, ha='center', va='center', fontsize=6, family='Times New Roman', zorder=3)
    mb = event.get('mb_event', event.get('mb', event.get('machine_breakdown', {}))) if event else {}
    mb_machine = mb.get('machine_id', mb.get('machine', None))
    mb_start = mb.get('start_time', mb.get('start', None)); mb_end = mb.get('end_time', mb.get('end', None))
    if mb_machine is not None and mb_start is not None and mb_end is not None:
        ax.axvspan(float(mb_start), float(mb_end), ymin=(int(mb_machine)-1)/max_machine, ymax=int(mb_machine)/max_machine, color='#d62728', alpha=.18, zorder=1)
        ax.text((float(mb_start)+float(mb_end))/2, int(mb_machine)-.35, f'MB M{int(mb_machine)}', color='#b22222', ha='center', fontsize=7)
    pt = event.get('pt_event', event.get('pt', event.get('processing_time', {}))) if event else {}
    pt_machine = pt.get('machine_id', pt.get('machine', None)); pt_start = pt.get('start_time', pt.get('start', None))
    pt_end = pt.get('actual_end_time', pt.get('end_time', pt.get('end', None)))
    if pt_machine is not None and pt_start is not None and pt_end is not None:
        ax.axvspan(float(pt_start), float(pt_end), ymin=(int(pt_machine)-1)/max_machine, ymax=int(pt_machine)/max_machine, facecolor='none', edgecolor='#7f3c8d', hatch='xx', lw=.8, zorder=4)
    ax.set_ylim(.5, max_machine+.5); ax.set_yticks(range(1,max_machine+1)); ax.set_yticklabels([f'M{i}' for i in range(1,max_machine+1)], family='Times New Roman')
    ax.set_title(title, loc='left', fontsize=10); ax.grid(axis='x', alpha=.2); ax.set_axisbelow(True)

def main():
    rs=rows(); valid=[r for r in rs if r.get('J') is not None]; methods=['IG','RS','Masked_DQN','GR_HM_PPO']; inst=sorted({r['base_instance'] for r in valid},key=lambda x:int(x[2:]))
    # severity summary
    with (OUT/'summary_by_severity.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['severity','method','n','mean_J','std_J','feasible_rate','mean_runtime_seconds'])
        for sev in ('light','heavy'):
            for m in methods:
                g=[r for r in valid if r.get('severity')==sev and r.get('method')==m]; vals=np.asarray([float(r['J']) for r in g])
                if len(vals): w.writerow([sev,m,len(vals),float(vals.mean()),float(vals.std()),float(np.mean([bool(r.get('feasible')) for r in g])),float(np.mean([float(r.get('runtime_seconds',0)) for r in g]))])
    # Figure 1: paired improvement vs IG by severity
    fig,ax=plt.subplots(1,2,figsize=(11,4.4),sharey=False)
    for j,sev in enumerate(('light','heavy')):
        piv={}
        for r in valid:
            if r.get('severity')==sev: piv.setdefault(r['scenario_id'],{})[r['method']]=float(r['J'])
        for m in methods[1:]:
            vals=[(p[m]-p['IG'])/(1+abs(p['IG'])) for p in piv.values() if m in p and 'IG' in p]
            ax[j].boxplot(vals,positions=[methods[1:].index(m)+1],widths=.55,patch_artist=True,boxprops={'facecolor':COLORS[m]},medianprops={'color':'black'})
        ax[j].axhline(0,color='black',lw=.8); ax[j].set_title(('轻度' if sev=='light' else '重度')+' MB+PT'); ax[j].set_xticks([1,2,3],['RS','Masked DQN','GR-HM-PPO']); ax[j].set_ylabel('相对IG的配对J差值'); ax[j].grid(axis='y',alpha=.2)
    fig.tight_layout(); fig.savefig(OUT/'fig1_severity_paired_boxplot.png',dpi=600,bbox_inches='tight'); fig.savefig(OUT/'fig1_severity_paired_boxplot.svg',format='svg',bbox_inches='tight'); plt.close(fig)
    # Figure 2: per-instance mean J
    fig,ax=plt.subplots(figsize=(11,4.6)); x=np.arange(len(inst))
    for m in methods:
        y=[np.mean([float(r['J']) for r in valid if r.get('base_instance')==n and r.get('method')==m]) if any(r.get('base_instance')==n and r.get('method')==m for r in valid) else np.nan for n in inst]
        ax.plot(x,y,marker='o',lw=1.8,label=LABELS[m],color=COLORS[m])
    ax.set_xticks(x,inst); ax.set_xlabel('Hurink算例'); ax.set_ylabel('平均综合目标值J'); ax.grid(axis='y',alpha=.2); ax.legend(ncol=4,frameon=False); fig.tight_layout(); fig.savefig(OUT/'fig2_instance_mean_J.png',dpi=600,bbox_inches='tight'); fig.savefig(OUT/'fig2_instance_mean_J.svg',format='svg',bbox_inches='tight'); plt.close(fig)
    # Figure 3: choose fastest available feasible record with a real schedule
    chosen=next((r for r in valid if r.get('method')=='GR_HM_PPO' and r.get('feasible') and r.get('final_schedule')),None)
    if chosen:
        manifest=json.loads((OUT/'hurink12_manifest.json').read_text(encoding='utf-8'))
        # The formal JSONL stores the frozen-run scenario id.  If a later
        # preparation call regenerated the manifest, IDs may differ; retain
        # the formal row and map only by immutable base-instance/severity/
        # ordinal for plotting, while recording the provenance warning.
        exact=next((s for s in manifest['scenarios'] if s['scenario_id']==chosen['scenario_id']),None)
        pool=[s for s in manifest['scenarios'] if s['base_instance']==chosen['base_instance'] and s['severity']==chosen['severity']]
        ordinal=sorted([r for r in valid if r.get('method')=='GR_HM_PPO' and r.get('base_instance')==chosen['base_instance'] and r.get('severity')==chosen['severity']], key=lambda r:r['scenario_id']).index(chosen)
        sc=exact or sorted(pool,key=lambda s:s['scenario_id'])[min(ordinal,len(pool)-1)]
        max_m=max(int(x.get('machine_id',1)) for x in sc['original_schedule'] + chosen['final_schedule']); event=sc['event']; orig=sc['original_schedule']; final=chosen['final_schedule']
        jobs=sorted({int(x.get('job_id',0)) for x in orig+final}); cmap=plt.cm.tab20(np.linspace(0,1,max(1,len(jobs)))); job_colors=[cmap[i%len(cmap)] for i in range(max(jobs+[0])+1)]
        changed={(int(x['job_id']),int(x['op_id'])) for x in final if any(int(y['job_id'])==int(x['job_id']) and int(y['op_id'])==int(x['op_id']) and (int(y.get('machine_id',0))!=int(x.get('machine_id',0)) or float(y.get('start_time',0))!=float(x.get('start_time',0))) for y in orig)}
        fig,axs=plt.subplots(2,1,figsize=(12,7.2),sharex=True)
        _schedule_plot(axs[0],orig,max_m,'(a) 原始调度与MB+PT扰动',event,job_colors)
        _schedule_plot(axs[1],final,max_m,'(b) GR-HM-PPO重调度结果',event,job_colors,changed)
        axs[1].set_xlabel('时间', family='SimSun');
        handles=[plt.Rectangle((0,0),1,1,facecolor='white',edgecolor='black',label='普通工序'),plt.Rectangle((0,0),1,1,facecolor='white',edgecolor='black',hatch='///',label='状态/机器调整'),plt.Rectangle((0,0),1,1,facecolor='none',edgecolor='#7f3c8d',hatch='xx',label='PT延长区间')]
        fig.legend(handles=handles,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.005)); fig.tight_layout(rect=(0,.06,1,1));
        fig.savefig(OUT/'fig3_typical_mbpt_gantt.png',dpi=600,bbox_inches='tight'); fig.savefig(OUT/'fig3_typical_mbpt_gantt.svg',format='svg',bbox_inches='tight'); plt.close(fig)
        (OUT/'gantt_selection.json').write_text(json.dumps({'selected_formal_scenario_id':chosen.get('scenario_id'),'plot_manifest_scenario_id':sc.get('scenario_id'),'base_instance':chosen.get('base_instance'),'coupling_label':chosen.get('coupling_label'),'manifest_id_exact_match':bool(exact),'reason':'first feasible GR-HM-PPO record with final_schedule; fixed file order; ordinal mapping used only if regenerated manifest differs'},ensure_ascii=False,indent=2),encoding='utf-8')
if __name__=='__main__': main()
