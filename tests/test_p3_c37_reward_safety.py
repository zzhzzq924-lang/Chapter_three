"""C37 reward safety regression tests (development-only manifests)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scr'), str(ROOT/'scr/experiments/ppo_slr')]
from run_p3_c35_operator_candidate_reward_joint_fix import load_scenarios, make_env, TRAIN_MANIFEST

def _scenario():
    return load_scenarios(TRAIN_MANIFEST)[0]

def test_v2_legal_intermediate_has_no_safety_penalty():
    env = make_env(_scenario(), max_steps=80, reward_mode='relative_ig_quality_reward_v2')
    action = next(i for i, ok in enumerate(env.action_mask) if ok)
    _, _, _, info = env.step(action)
    assert info.get('safety_penalty', 0.0) == 0.0

def test_v2_illegal_entry_keeps_original_penalty():
    env = make_env(_scenario(), max_steps=80, reward_mode='relative_ig_quality_reward_v2')
    _, reward, done, info = env.step(-1)
    assert done is True
    assert reward == env.illegal_action_penalty
    assert info.get('reward_mode_applied') == 'legacy_safety_override'

def test_v2_truncation_keeps_penalty():
    env = make_env(_scenario(), max_steps=1, reward_mode='relative_ig_quality_reward_v2')
    action = next(i for i, ok in enumerate(env.action_mask) if ok)
    _, reward, done, info = env.step(action)
    assert done is True and info.get('stop_reason') == 'max_steps_reached'
    assert info.get('safety_penalty') == env.truncated_penalty
    assert reward <= env.truncated_penalty

