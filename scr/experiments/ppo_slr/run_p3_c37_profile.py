"""Profile one fixed development episode and context-copy activity."""
import cProfile, io, json, pstats, sys, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import candidate_move_generator as cmg
from run_p3_c35_operator_candidate_reward_joint_fix import load_scenarios, DEV_MANIFEST, make_policy, evaluate
from greedy_residual_observation import build_greedy_residual_observation_from_env
from local_rescheduling_env import LocalReschedulingEnv

def main():
    scenarios=load_scenarios(DEV_MANIFEST); scenario=scenarios[0]; p=make_policy(seed=735)
    # build via evaluator's environment factory to preserve production semantics
    from run_p3_c35_operator_candidate_reward_joint_fix import make_env
    env=make_env(scenario,max_steps=80)
    cmg.COPY_PROFILE_ENABLED=True; cmg.reset_copy_profile(); pr=cProfile.Profile(); start=time.perf_counter(); pr.enable()
    actions=[]
    while not env.done and env.step_count<80:
        obs=build_greedy_residual_observation_from_env(env)
        d=p.forward_observation(obs,deterministic=True,forced_gate_id=1 if any(obs.residual_flat_action_mask) else None)
        actions.append(int(d.flat_action_index)); env.step(int(d.flat_action_index))
    result=env.final_result(); pr.disable(); elapsed=time.perf_counter()-start
    stream=io.StringIO(); pstats.Stats(pr,stream=stream).sort_stats('cumulative').print_stats(15)
    out=ROOT/'results/p3_c37_context_copy_and_reward_safety'; out.mkdir(parents=True,exist_ok=True)
    (out/'profile_stats.txt').write_text(stream.getvalue(),encoding='utf-8')
    payload={'scenario_id':scenario.scenario_id,'steps':env.step_count,'elapsed_seconds':elapsed,'final_J':result.get('final_J',result.get('J')),'feasible':result.get('feasible'),'truncated':result.get('truncated'),'copy_profile':cmg.get_copy_profile(),'actions':actions,'formal_test_accessed':False}
    (out/'copy_profile.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2),encoding='utf-8'); print(json.dumps(payload,ensure_ascii=False))
if __name__=='__main__': main()

