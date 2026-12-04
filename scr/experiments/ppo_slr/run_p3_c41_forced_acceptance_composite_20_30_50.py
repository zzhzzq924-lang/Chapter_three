"""Run frozen-plan F20/F30/F50 composite-only 100-step experiments."""
import sys
import run_p3_c41_forced_acceptance_composite as composite
base=composite.base
base.PLAN=base.OUT/'forced_acceptance_composite_10_plan.json'
base.RESULTS=base.OUT/'forced_acceptance_composite_20_30_50_results.jsonl'
sys.argv=[sys.argv[0],'--strategies','F20,F30,F50']
if __name__=='__main__': base.main()

