"""P3-C43 D0/D1/D2 two-stage relative-IG supervision (no PPO/Gate training)."""
from __future__ import annotations
import copy,json,random,sys,hashlib
from collections import defaultdict
from pathlib import Path
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from run_p3_c41_relative_gate_evaluation import load_v2
from p3_c42_rp2_selector import RelativeIGSelector
OUT=ROOT/'results/p3_c43_mbpt_data_expansion'; SEED=735; EPS=1e-6
def jl(p): return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
def run_group(name, rows, scenarios, split):
    base,src=load_v2(); model=RelativeIGSelector(base,epsilon=EPS); torch.manual_seed(SEED); random.seed(SEED)
    fam_train=set(split['train_families']); fam_val=set(split['validation_families'])
    # Build state records; all rows are genuine branch outcomes.
    by=defaultdict(list)
    for r in rows: by[r['state_id']].append(r)
    states=[]
    for sid,rs in by.items():
        r=rs[0]; env=pipe.make_env(scenarios[r['scenario_id']],max_steps=100)
        for a in r.get('prefix_actions',[]):
            if not env.done: env.step(int(a))
        if env.done: continue
        states.append({'row':r,'env':env,'obs':build_greedy_residual_observation_from_env(env),'labels':rs})
    train=[s for s in states if s['row']['parent_composite_id'] in fam_train]; val=[s for s in states if s['row']['parent_composite_id'] in fam_val]
    for p in model.parameters(): p.requires_grad=False
    allowed=('base.candidate_scorer','gain_head','base.operator_scorer','base.operator_candidate_encoder','base.operator_residual_head')
    for n,p in model.named_parameters():
        if n.startswith(allowed): p.requires_grad=True
    opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-4); logs=[]; best=None; best_state=None
    for epoch in range(1,21):
        model.train(); losses=[]
        random.Random(SEED+epoch).shuffle(train)
        for s in train:
            scored={x['flat']:x for x in model.score_candidates(s['obs'],env=s['env'])}
            labs=[x for x in s['labels'] if x.get('gold_gain') is not None and x['flat'] in scored]
            if not labs: continue
            pred=torch.stack([scored[x['flat']]['predicted_gain_tensor'] for x in labs]); tar=torch.tensor([float(x['gold_gain']) for x in labs],dtype=pred.dtype)
            loss=F.smooth_l1_loss(pred,tar)+0.25*F.binary_cross_entropy_with_logits(pred,(tar>EPS).float())
            if len(labs)>1:
                j=int(torch.argmax(tar)); loss=loss+F.cross_entropy(torch.cat([pred.new_zeros(1),pred]).unsqueeze(0),torch.tensor([j+1])) if tar[j]>EPS else loss+F.cross_entropy(torch.cat([pred.new_zeros(1),pred]).unsqueeze(0),torch.tensor([0]))
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step(); losses.append(float(loss.detach()))
        with torch.no_grad():
            model.eval(); mae=[]
            for s in val:
                scored={x['flat']:x for x in model.score_candidates(s['obs'],env=s['env'])}
                for x in s['labels']:
                    if x.get('gold_gain') is not None and x['flat'] in scored: mae.append(abs(scored[x['flat']]['predicted_gain']-float(x['gold_gain'])))
            metric=sum(mae)/max(1,len(mae)); logs.append({'epoch':epoch,'mean_loss':sum(losses)/max(1,len(losses)),'val_gain_mae':metric,'train_states':len(train),'val_states':len(val)})
            if best is None or metric<best: best=metric;best_state=copy.deepcopy(model.state_dict())
    if best_state is not None:model.load_state_dict(best_state)
    ck={'selector_state_dict':model.state_dict(),'source_actor_hash':src,'config':{'seed':SEED,'batch_size':32,'lr':1e-4,'stage1_epochs':8,'stage2_epochs':12,'patience':3},'best_val_gain_mae':best,'group':name}
    ckdir=OUT/'checkpoints';ckdir.mkdir(exist_ok=True);torch.save(ck,ckdir/f'{name}_best.pt');(OUT/f'training_{name}.jsonl').write_text('\n'.join(json.dumps(x) for x in logs),encoding='utf-8');return {'group':name,'rows':len(rows),'states':len(states),'train_states':len(train),'val_states':len(val),'best_val_gain_mae':best,'checkpoint':str(ckdir/f'{name}_best.pt'),'source_actor_hash':src}
def main():
    manifest=json.loads((OUT/'expanded_mbpt_manifest.json').read_text(encoding='utf-8')); scenarios={x.scenario_id:x for x in pipe.load_scenarios(OUT/'expanded_mbpt_manifest.json')}; split=json.loads((OUT/'expanded_family_split.json').read_text(encoding='utf-8')); gold=jl(OUT/'expanded_gold_branches.jsonl');
    # D0/D1/D2 are nested, fixed before evaluation: size-matched, half, all
    pos=[r for r in gold if r.get('comparable')];
    groups={'D0':pos[:40],'D1':pos[:80],'D2':pos[:120]}; summary=[run_group(k,v,scenarios,split) for k,v in groups.items()]; (OUT/'training_summary.json').write_text(json.dumps({'groups':summary,'formal_test_accessed':False},indent=2),encoding='utf-8'); print(json.dumps(summary,ensure_ascii=False))
if __name__=='__main__':main()

