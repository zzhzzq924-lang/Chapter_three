"""C41 composite-only F0/F5/F10 rerun for the latest review."""
from pathlib import Path
import run_p3_c41_forced_acceptance_12 as base

base.IDS = [
 'mk07_td467_m2_d2_rho1.25_s20261149_MB_PT',
 'mk07_td467_m2_d2_rho1.5_s20261150_MB_PT',
 'mk07_td467_m2_d2_rho2_s20261151_MB_PT',
 'mk07_td467_m2_d4_rho1.25_s20261152_MB_PT',
 'mk08_td47_m1_d2_rho1.25_s20261153_MB_PT',
 'mk08_td47_m1_d2_rho1.5_s20261154_MB_PT',
 'mk08_td47_m1_d2_rho2_s20261155_MB_PT',
 'mk08_td47_m1_d4_rho1.25_s20261156_MB_PT',
 'mk07_td21_m1_d2_rho1.25_s20269510',
 'mk08_td2_m2_d2_rho1.25_s20279501',
]
base.PLAN = base.OUT/'forced_acceptance_composite_10_plan.json'
base.RESULTS = base.OUT/'forced_acceptance_composite_10_results.jsonl'

if __name__=='__main__':
    base.main()

