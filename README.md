# Chapter_three

This repository archives the reproducible evidence for the Chapter 3 GR-HM-PPO study.

## P3-C17

P3-C17 corrected mature Risk Gate decision-state sampling. It contains the 150-event full-decision sample audit and the initial composite Gate diagnostic.

## P3-C18

P3-C18 restores the original complete protocol:

IG -> forced INTERVENE conditional Residual proposal -> independent Benefit/Harm/Gain Risk Gate -> approved proposal or IG fallback -> environment step.

It adds grouped event-level OOF calibration, strict Actor-Gate hash binding, truncation-aware label validation, and fixed MK07-MK08 development evaluation. Formal test data remain sealed.

Run locally from the original workspace:

```powershell
python scr/experiments/ppo_slr/run_p3_c18_gate_retraining.py
python scr/experiments/ppo_slr/run_p3_c18_dev_evaluation.py
```

The large Actor/Gate binaries are kept outside the Git repository; their paths and SHA-256 values are recorded in the local model registry and reports.
