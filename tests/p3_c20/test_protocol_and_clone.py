"""Small deterministic P3-C20 regression checks; development assets only."""
import copy, json, sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]; HERE=ROOT/'scr/experiments/ppo_slr'; sys.path[:0]=[str(ROOT/'scr'),str(HERE)]
from run_p3_c19_actor_quality_diagnosis import clone_env, finish
from run_p3_c11_v1_preservation import env, scenario
def test_clone_does_not_alias_context():
    rows=json.loads((ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json').read_text(encoding='utf-8'))['scenarios']; e=env(scenario(rows[0])); b=clone_env(e); assert b is not e; assert b.context is not e.context; assert b.context.repaired_map is not e.context.repaired_map
def test_clone_transition_equivalence():
    rows=json.loads((ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json').read_text(encoding='utf-8'))['scenarios']; e=env(scenario(rows[0])); i=[j for j,x in enumerate(e.get_action_mask()) if x][0]; a=copy.deepcopy(e); c=clone_env(e); _,ra,da,ia=a.step(i); _,rc,dc,ic=c.step(i); assert (ra,da,ia.get('current_J'))==(rc,dc,ic.get('current_J'))

