"""C53 adapter and formal-result integrity checks."""
import json
from pathlib import Path
from hurink_rdata_adapter import INSTANCE_NAMES, load_and_validate, build_checked_initial_schedule

ROOT = Path(__file__).resolve().parents[3]

def test_all_hurink_scales_and_initial_schedules():
    expected = {
        'LA01': (10, 5, 50), 'LA03': (10, 5, 50), 'LA06': (15, 5, 75), 'LA08': (15, 5, 75),
        'LA16': (10, 10, 100), 'LA18': (10, 10, 100), 'LA21': (15, 10, 150), 'LA23': (15, 10, 150),
        'LA26': (20, 10, 200), 'LA28': (20, 10, 200), 'LA36': (15, 15, 225), 'LA38': (15, 15, 225),
    }
    for name in INSTANCE_NAMES:
        inst, report = load_and_validate(name)
        assert report['valid']
        assert (inst['num_jobs'], inst['num_machines'], len(build_checked_initial_schedule(inst))) == expected[name]
        assert all(int(o['machine_id']) >= 1 for o in build_checked_initial_schedule(inst))

def test_formal_record_cardinality_and_feasibility():
    p = ROOT / 'results/p3_c53_hurink12_mbpt/formal_results.jsonl'
    if not p.exists():
        return
    rows = [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
    assert len(rows) == 960
    counts = {m: sum(r['method'] == m for r in rows) for m in ('IG','RS','Masked_DQN','GR_HM_PPO')}
    assert counts == {'IG': 240, 'RS': 240, 'Masked_DQN': 240, 'GR_HM_PPO': 240}
    assert all(r.get('feasible') and not r.get('truncated') for r in rows)
