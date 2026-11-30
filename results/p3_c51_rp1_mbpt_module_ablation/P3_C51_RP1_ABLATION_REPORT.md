# P3-C51-RP1 修正版模块消融报告

- 900条修正版真实Episode：六组×150，max_steps=100。
- A0/A1/A4 使用真实冻结 C48-RP1 PPO；A5 使用独立监督阶段模型；A3 不调用模型；A2 真实走IG。
- 原C51结果保存在 `results/p3_c51_mbpt_module_ablation/`，本报告只解释修正版独立目录。

## 汇总

|方法|n|平均J|可行率|显式有效率|平均时间(s)|
|---|---:|---:|---:|---:|---:|
|A0_FULL|150|2.069287|1.000|1.000|2.433|
|A1_WO_GRAPH|150|3.487860|1.000|1.000|2.136|
|A2_WO_JOINT|150|3.487860|1.000|1.000|1.019|
|A3_WO_POLICY|150|2.069287|1.000|1.000|2.382|
|A4_WO_RESERVATION|150|3.428313|1.000|1.000|2.003|
|A5_WO_PPO|150|2.111293|1.000|1.000|2.297|

## 重要审计结论

A0的冻结checkpoint实际SHA为 `09e3a50426c848a0ad40cdefc517dd5e676ce903e375c835ce05899c56ad0152`，不是监督模型。A5的监督checkpoint独立保存并记录SHA。A3的概率字段保持为空，A2不生成solver plan。A4不再使用任意legal[0]，而是在独立普通环境中按spec精确匹配，失败则按统一规则回退IG。

## 复现
```powershell
python scr/experiments/ppo_slr/test_p3_c51_rp1_policy.py
python scr/experiments/ppo_slr/run_p3_c51_rp1_mbpt_module_ablation.py --validate10 --resume
python scr/experiments/ppo_slr/run_p3_c51_rp1_mbpt_module_ablation.py --formal --resume
python scr/experiments/ppo_slr/build_p3_c51_rp1_artifacts.py
```

