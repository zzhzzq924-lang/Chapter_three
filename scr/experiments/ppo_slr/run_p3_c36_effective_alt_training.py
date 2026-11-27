"""P3-C36 entry point; uses the corrected C35 data/gradient pipeline."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault('P3_TRAINING_OUTPUT_DIR', str(ROOT/'results/p3_c36_effective_alt_training'))
from run_p3_c35_operator_candidate_reward_joint_fix import main

if __name__ == '__main__':
    main()

