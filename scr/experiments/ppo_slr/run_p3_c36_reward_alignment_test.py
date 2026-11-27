"""Verify counterfactual reward is cached before context/candidate mutation."""
import json
from pathlib import Path
from run_p3_c35_operator_candidate_reward_joint_fix import load_scenarios, make_env, TRAIN_MANIFEST
from greedy_residual_observation import build_greedy_residual_observation_from_env

ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'results/p3_c36_effective_alt_training'; OUT.mkdir(parents=True,exist_ok=True)
def main():
    env=None; selected=None; expected=None
    for s in load_scenarios(TRAIN_MANIFEST)[:32]:
        e=make_env(s,reward_mode='relative_ig_quality_reward_v2')
        for _ in range(3):
            o=build_greedy_residual_observation_from_env(e)
            for i,x in enumerate(o.residual_flat_action_mask):
                if x:
                    snap=e._counterfactual_gain(i)
                    if snap.get('valid') and abs(float(snap.get('gain') or 0.0))>1e-6:
                        env=e; selected=i; expected=snap; break
            if env is not None or e.done: break
            e.step(o.greedy_flat_action_index)
        if env is not None: break
    if env is None: raise RuntimeError('no residual state found')
    snapshot=env._counterfactual_gain(selected); _,reward,done,info=env.step(selected)
    logged=info.get('counterfactual_gain'); valid=bool(snapshot.get('valid'))
    result={'scenario_id':env.scenario_id,'action_index':selected,'snapshot':snapshot,'logged_gain':logged,'reward':reward,'done':done,'aligned':(logged==0.0 if not valid else abs(float(logged)-float(snapshot['gain']))<1e-9),'formal_test_accessed':False}
    if not result['aligned']: raise AssertionError(result)
    (OUT/'reward_alignment_test.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(result,ensure_ascii=False))
if __name__=='__main__': main()

