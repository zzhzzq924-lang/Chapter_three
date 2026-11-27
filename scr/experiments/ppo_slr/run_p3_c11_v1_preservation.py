"""P3-C11: preserve the mature V1 network and minimally adapt MB+PT.

This is intentionally separate from P3-C9.  It loads the original
16/12/15/18 Actor strictly, audits V1 observations in the joint environment,
continues Stage-C training from the three mature 600-update checkpoints, and
fits a separate composite Gate.  Test data are never read.
"""
from __future__ import annotations
import copy,hashlib,json,math,pickle,random,sys
from pathlib import Path
import numpy as np, torch
from sklearn.ensemble import ExtraTreesClassifier,ExtraTreesRegressor
ROOT=Path(__file__).resolve().parents[3]; HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/"scr"));sys.path.insert(0,str(HERE))
import mature_gr_ppo_trainer as mm
from mature_gr_ppo_trainer import MatureGRPPOTrainer
from greedy_residual_hierarchical_policy_network import GreedyResidualHierarchicalPolicyNetwork
from greedy_residual_action_space import INTERVENE
from greedy_residual_observation import build_greedy_residual_observation_from_env,GATE_FEATURE_NAMES
from unified_v2_policy_adapter import build_v2_policy_observation
from composite_disturbance import classify_composite_event
from interrupted_operation_model import classify_operations_for_breakdown_rescheduling
from processing_time_disturbance import classify_processing_time_extension
from fjsp_parser import load_fjsp_instance
from local_rescheduling_env import LocalReschedulingEnv

OUT=ROOT/"results"/"p3_c11_v1_preservation_20261125"; TRAIN=ROOT/"results/p3_c4_training_preparation_20261125/expanded_train_manifest.json"; DEV=ROOT/"results/p3_c4_training_preparation_20261125/expanded_dev_manifest.json"; ACTOR_DIR=ROOT/"results/formal_experiments/gr_hm_ppo_complete_training_matrix_20260720_145022/current_all"
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def rows(p): return json.loads(Path(p).read_text(encoding="utf-8"))["scenarios"]
def scenario(r):
    n=r["base_instance"]; i=load_fjsp_instance(str(ROOT/"data"/f"{n}.txt")); return type("S",(),{"scenario_id":r["scenario_id"],"instance_name":n,"metadata":{"instance":i,"original_schedule":copy.deepcopy(r["original_schedule"]),"disturbance_event":copy.deepcopy(r["event"]),"row":r}})()
def env(s, max_repair_steps=80):
    m=s.metadata; ev=copy.deepcopy(m["disturbance_event"]); org=copy.deepcopy(m["original_schedule"])
    if ev.get("type")=="machine_breakdown": c=classify_operations_for_breakdown_rescheduling(org,ev,float(ev["start_time"]))
    elif ev.get("type")=="processing_time_extension": c=classify_processing_time_extension(org,ev)
    else: c=classify_composite_event(org,ev)
    e=LocalReschedulingEnv(instance=m["instance"],original_schedule=org,disturbance_event=ev,affected_operations=c.get("affected_operations",[]),frozen_operations=c.get("frozen_operations",[]),adjustable_operations=c.get("adjustable_operations",[]),max_repair_steps=int(max_repair_steps),scenario_id=s.scenario_id,candidate_evaluation_mode="immediate_only",candidate_feature_mode="lightweight_v1",dynamic_scope_enabled=True); e.reset(); return e
def audit_v1(rs):
    out=[]
    for r in rs:
        e=env(scenario(r)); o=build_greedy_residual_observation_from_env(e); out.append({"scenario_id":r["scenario_id"],"mode":r.get("scenario_mode"),"global_dim":len(o.global_features),"operator_dim":len(o.operator_features[0]) if o.operator_features else 12,"candidate_dim":len(next(iter(o.candidate_features_by_operator.values()))[0]) if any(o.candidate_features_by_operator.values()) else 15,"gate_dim":len(o.gate_features),"finite":all(math.isfinite(float(x)) for x in o.global_features+o.gate_features),"v1_global_names":list(o.feature_names),"v1_gate_names":list(o.gate_feature_names)})
    return out
def strict_actor(src,seed):
    p=GreedyResidualHierarchicalPolicyNetwork(16,12,15,18,hidden_dim=64,seed=seed,gate_accept_prior=0.65); ck=torch.load(src,map_location="cpu",weights_only=False); src_state=ck["policy_state_dict"]; target=p.state_dict(); core={k:v for k,v in src_state.items() if k in target and tuple(v.shape)==tuple(target[k].shape)}; p.load_state_dict(core,strict=True); return p
def direct(p,rs,force=False):
    out=[]
    old=mm.build_greedy_residual_observation_from_env; mm.build_greedy_residual_observation_from_env=build_greedy_residual_observation_from_env
    try:
        for r in rs:
            e=env(scenario(r)); steps=0; prop=0; illegal=0; tr=[]
            while not e.done and steps<40:
                o=build_greedy_residual_observation_from_env(e); forced=INTERVENE if force and any(o.residual_flat_action_mask) else None; d=p.forward_observation(o,deterministic=True,forced_gate_id=forced); prop+=int(int(d.flat_action_index)!=int(o.greedy_flat_action_index)); illegal+=int(not e.action_mask[d.flat_action_index]); e.step(int(d.flat_action_index)); tr.append({"action":int(d.flat_action_index),"greedy":int(o.greedy_flat_action_index),"gate":int(d.gate_id)}); steps+=1
            f=e.final_result(); out.append({"scenario_id":r["scenario_id"],"steps":steps,"proposals":prop,"illegal":illegal,"feasible":bool(f.get("feasible")),"final_J":f.get("final_J"),"trace":tr})
    finally: mm.build_greedy_residual_observation_from_env=old
    return out
def train(p,rs,seed,updates=200):
    opt=torch.optim.Adam(p.parameters(),lr=3e-4); t=MatureGRPPOTrainer(p,opt,0.2,0.5,0.01,0.99,0.95,"huber",1.0); rng=random.Random(12000+seed); logs=[]; old=mm.build_greedy_residual_observation_from_env; mm.build_greedy_residual_observation_from_env=build_greedy_residual_observation_from_env
    try:
        for u in range(1,updates+1):
            s=scenario(rs[rng.randrange(len(rs))]); e=env(s); b=t.collect_rollout(e,40,forced_gate_id_when_legal=INTERVENE); z=t.update_once(b); f=t.last_rollout_diagnostics["final_result"]; logs.append({"update":u,"scenario_id":s.scenario_id,"forced":t.last_rollout_diagnostics.get("forced_gate_count",0),"done":t.last_rollout_diagnostics.get("episode_done"),"truncated":bool(f.get("truncated",False)),"feasible":bool(f.get("feasible",False)),"J":f.get("final_J"),"steps":len(b),"loss":z.get("total_loss_before_update")})
    finally: mm.build_greedy_residual_observation_from_env=old
    return logs
def gate(p,rs,limit=200):
    X=[]; y=[]; meta=[]
    for r in rs:
        e=env(scenario(r)); st=0
        while not e.done and st<40 and len(X)<limit:
            o=build_greedy_residual_observation_from_env(e); d=p.forward_observation(o,deterministic=True,forced_gate_id=INTERVENE if any(o.residual_flat_action_mask) else None)
            if d.flat_action_index==o.greedy_flat_action_index: e.step(int(o.greedy_flat_action_index)); st+=1; continue
            a=copy.deepcopy(e); b=copy.deepcopy(e); a.step(int(o.greedy_flat_action_index)); b.step(int(d.flat_action_index))
            for z in (a,b):
                for _ in range(40):
                    if z.done: break
                    oz=build_greedy_residual_observation_from_env(z); z.step(int(oz.greedy_flat_action_index))
            ja=float(a.final_result().get("final_J",1e9)); jb=float(b.final_result().get("final_J",1e9)); X.append(list(map(float,o.gate_features))+[float(d.flat_action_index),float(d.selected_candidate_rank)]); y.append(int(jb<ja)); meta.append({"scenario_id":r["scenario_id"],"J_ig":ja,"J_residual":jb,"label":int(jb<ja)}); e.step(int(o.greedy_flat_action_index)); st+=1
    x=np.asarray(X); yy=np.asarray(y); models=[]
    for i in range(5):
        m=ExtraTreesClassifier(n_estimators=200,max_features="sqrt",random_state=13000+i,min_samples_leaf=2,class_weight="balanced"); m.fit(x,yy); pickle.dump(m,(OUT/f"v1_gate_member_{i}.pkl").open("wb")); models.append(m)
    reg=ExtraTreesRegressor(n_estimators=200,random_state=14000,min_samples_leaf=2); reg.fit(x,np.asarray([m["J_ig"]-m["J_residual"] for m in meta])); pickle.dump(reg,(OUT/"v1_gate_gain_regressor.pkl").open("wb")); (OUT/"v1_gate_dataset.json").write_text(json.dumps({"rows":len(X),"input_dim":int(x.shape[1]),"positive_rate":float(yy.mean()) if len(yy) else 0.0,"future_J_excluded_from_X":True,"meta":meta},ensure_ascii=False,indent=2),encoding="utf-8"); return len(X),float(yy.mean())
def main():
    OUT.mkdir(parents=True,exist_ok=True); tr=rows(TRAIN); dv=rows(DEV); updates=int(__import__("os").environ.get("P3C11_UPDATES","200")); payload={"schema":"gr_hm_ppo_observation_v1","formal_test_accessed":False,"v1_audit":audit_v1(tr[:24]),"seeds":{}}
    for seed in (0,1,2):
        src=ACTOR_DIR/f"seed_{seed}/checkpoints/policy_update_600.pt"; p0=strict_actor(src,100+seed); payload["seeds"][str(seed)]={"source":str(src),"source_sha256":sha(src),"strict_load":True,"parameter_count":sum(x.numel() for x in p0.parameters())}; payload["seeds"][str(seed)]["direct_dev"] = direct(p0,dv[:8],False); logs=train(p0,tr,seed,updates); torch.save({"policy_state_dict":p0.state_dict(),"seed":seed,"updates":updates,"schema":"gr_hm_ppo_observation_v1"},OUT/f"v1_actor_seed_{seed}_update_{updates}.pt"); (OUT/f"v1_actor_seed_{seed}_training.json").write_text(json.dumps(logs,ensure_ascii=False,indent=2),encoding="utf-8"); payload["seeds"][str(seed)]["training_updates"]=updates; payload["seeds"][str(seed)]["forced_residual_total"]=sum(x["forced"] for x in logs); payload["seeds"][str(seed)]["continued_dev"] = direct(p0,dv[:8],False)
    p=strict_actor(OUT/f"v1_actor_seed_0_update_{updates}.pt",100); gate_rows,positive=gate(p,tr); payload["gate"]={"rows":gate_rows,"positive_rate":positive,"members":5,"trees_per_member":200}; (OUT/"p3_c11_v1_results.json").write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding="utf-8"); print(json.dumps({"status":"P3_C11_V1_ADAPTATION_COMPLETED","updates":updates,"gate_rows":gate_rows,"gate_positive_rate":positive,"test_accessed":False},ensure_ascii=False))
if __name__=="__main__": main()

