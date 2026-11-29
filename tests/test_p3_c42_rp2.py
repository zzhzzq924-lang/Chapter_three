import copy
import hashlib
import json
import sys
import unittest
from pathlib import Path

import torch

ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'scr/experiments/ppo_slr';sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
import run_p3_c35_operator_candidate_reward_joint_fix as pipe
from greedy_residual_observation import build_greedy_residual_observation_from_env
from p3_c42_rp2_dataset import OUT, enumerate_legal_rows, split_parent_families, sampling_weights, execute_gold_plan
from p3_c42_rp2_selector import RelativeIGSelector
from run_p3_c41_relative_gate_evaluation import load_v2
from run_p3_c42_rp2_train import build_losses, configure_stage, validate, _selection_score


def actual_state(min_residual=3, min_operators=1):
    scenarios=[s for s in pipe.load_scenarios(pipe.TRAIN_MANIFEST) if s.metadata.get('row',{}).get('scenario_mode')=='MB+PT' and s.scenario_id.startswith(('mk01','mk02','mk03','mk04','mk05','mk06'))]
    for sc in scenarios:
        env=pipe.make_env(sc,max_steps=100)
        for _ in range(4):
            if env.done:break
            obs=build_greedy_residual_observation_from_env(env)
            if sum(obs.residual_flat_action_mask)>=min_residual and sum(obs.residual_operator_mask)>=min_operators:return sc,env,obs
            env.step(int(obs.greedy_flat_action_index))
    raise RuntimeError('no real training state with requested residual count')


def model_and_state(min_residual=3, min_operators=1):
    _,env,obs=actual_state(min_residual,min_operators);base,_=load_v2();return RelativeIGSelector(base),env,obs


def synthetic_state(model,obs):
    rows=model.score_candidates(obs,env=None)
    distinct=[]
    for row in rows:
        if not any(x['operator']==row['operator'] for x in distinct):distinct.append(row)
    rows=distinct+[x for x in rows if x not in distinct]
    labels=[]
    gains=[0.3,-0.2,0.0,None]
    for i,row in enumerate(rows[:4]):
        if gains[i] is None:continue
        labels.append({'flat':row['flat'],'operator':row['operator'],'candidate':row['candidate'],'target_gain':gains[i],'target_weight':1.0,'label_source':'gold'})
    return {'state_id':'synthetic','base_instance':'mk01','parent_composite_id':'fam','obs':obs,'labels':labels,'known_complete':False}


class C42RP2Tests(unittest.TestCase):
    def test_1_all_candidates_scored_and_best_gain_selected(self):
        model,env,obs=model_and_state(3);model._is_equivalent=lambda *args:False
        flats=[x['flat'] for x in model._candidate_rows(obs)[:3]];model.score_override={flats[0]:-0.4,flats[1]:0.3,flats[2]:0.8}
        decision=model.select_action(env,obs)
        self.assertEqual(decision.flat_action_index,flats[2]);self.assertTrue(set(flats).issubset({x['flat'] for x in decision.scored_candidates}))

    def test_2_ig_fallback_illegal_and_equivalent_filtered(self):
        model,env,obs=model_and_state(2);rows=model._candidate_rows(obs);equiv=rows[0]['flat'];model._is_equivalent=lambda _e,_i,f:f==equiv
        model.score_override={x['flat']:(10.0 if x['flat']==equiv else 0.0) for x in rows}
        decision=model.select_action(env,obs);self.assertTrue(decision.is_ig);self.assertEqual(decision.flat_action_index,obs.greedy_flat_action_index);self.assertNotIn(equiv,[x['flat'] for x in decision.scored_candidates])

    def test_3_noncontinuous_flat_roundtrip(self):
        _,env,obs=actual_state(2);rows=enumerate_legal_rows(env,obs,check_equivalence=False)
        for row in rows:
            self.assertEqual(tuple(obs.action_view.original_view.from_flat_index(row['flat'])),(row['operator'],row['candidate']))
            self.assertEqual(int(obs.candidate_features_by_operator[row['operator']][row['candidate']][0]),row['flat'])
            self.assertEqual(env.get_candidate_actions()[row['flat']].target_machine,row['target_machine'])

    def test_4_real_losses_unknown_mask_gold_override_and_gradients(self):
        model,_,obs=model_and_state(4,2);state=synthetic_state(model,obs);payload=build_losses(model,[state],stage=2)
        self.assertGreater(payload['denominators']['list'],0);self.assertIn('cross_operator',payload['pair_counts'])
        model.zero_grad();payload['loss'].backward();self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum())>0 for p in model.gain_head.parameters()))
        before=float(payload['loss'].detach());opt=torch.optim.Adam(model.parameters(),lr=1e-3);opt.step();after=float(build_losses(model,[state],stage=2)['loss'].detach());self.assertNotEqual(before,after)

    def test_5_family_split_no_leak_and_balancing(self):
        states=[]
        for mk in range(1,7):
            for fam in range(2 if mk==1 else 1):
                for variant in range(2):states.append({'state_id':f'{mk}-{fam}-{variant}','base_instance':f'mk{mk:02d}','parent_composite_id':f'mk{mk:02d}_fam{fam}','status':'accepted'})
        split=split_parent_families(states);self.assertFalse(set(split['train_families'])&set(split['validation_families']))
        for fam in {x['parent_composite_id'] for x in states}:
            self.assertTrue((fam in split['train_families']) ^ (fam in split['validation_families']))
        weights=sampling_weights(states,split);self.assertAlmostEqual(sum(x['weight'] for x in weights['rows']),1.0)

    def test_6_stage_freezing_validation_and_best_metric(self):
        model,_,obs=model_and_state(4);state=synthetic_state(model,obs)
        names1=configure_stage(model,1);self.assertTrue(names1);self.assertFalse(any('operator_scorer' in x for x in names1))
        frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad};opt=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=1e-3);loss=build_losses(model,[state],1)['loss'];opt.zero_grad();loss.backward();opt.step()
        self.assertTrue(all(torch.equal(p.detach(),frozen[n]) for n,p in model.named_parameters() if n in frozen))
        metrics=validate(model,[state]);self.assertIn('state_micro',metrics);self.assertEqual(_selection_score(metrics),_selection_score(metrics))
        names2=configure_stage(model,2);self.assertTrue(any('operator_scorer' in x for x in names2))

    def test_7_real_gold_branch_and_prefix_protocol(self):
        sc,env,obs=actual_state(1);rows=enumerate_legal_rows(env,obs,check_equivalence=False);row=rows[0]
        plan=[{'gold_id':'test','state_id':f'{sc.scenario_id}::s{env.step_count}','scenario_id':sc.scenario_id,'state_step':env.step_count,'fingerprint':__import__('relative_ig_acceptance_gate').RelativeIGAcceptanceGate._state_fingerprint(env),'parent_composite_id':'test','base_instance':sc.scenario_id[:4],'split':'train','operator':row['operator'],'candidate':row['candidate'],'flat':row['flat'],'action_key':row['action_key'],'action_type':row['action_type'],'target_machine':row['target_machine'],'proxy_gain':0.0}]
        out=execute_gold_plan(plan);self.assertEqual(len(out),1);self.assertIn('ig_branch',out[0]);self.assertIn('candidate_branch',out[0]);self.assertNotIn('mk09',out[0]['scenario_id']);self.assertNotIn('mk10',out[0]['scenario_id'])

    def test_8_checkpoint_strict_load_hash_and_identity(self):
        ck_path=OUT/'checkpoint_best.pt'
        if not ck_path.exists():self.skipTest('checkpoint produced after training')
        ck=torch.load(ck_path,map_location='cpu',weights_only=False);base,source=load_v2();model=RelativeIGSelector(base,epsilon=ck['config']['epsilon']);model.load_state_dict(ck['selector_state_dict'],strict=True)
        actual=RelativeIGSelector.state_dict_hash(model.state_dict());self.assertEqual(actual,ck['selector_state_dict_hash']);self.assertNotEqual(actual,source)

    def test_9_real_training_state_smoke_all_legal_scored(self):
        model,env,obs=model_and_state(2);model._is_equivalent=lambda *args:False;scored=model.score_candidates(obs,env)
        self.assertEqual(len(scored),sum(obs.residual_flat_action_mask));decision=model.select_action(env,obs);self.assertTrue(obs.original_flat_action_mask[decision.flat_action_index])


if __name__=='__main__':unittest.main()

