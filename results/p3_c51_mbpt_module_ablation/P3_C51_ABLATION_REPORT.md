# P3-C51 模块消融实验报告

- 真实Episode：900（六组×150），统一C50 manifest，max_steps=100。
- 正式test范围：本轮使用C50固定MB+PT场景；未改目标J、物理约束或完整算法资产。

## 方法定义

|组别|移除模块|
|---|---|
|A0_FULL|完整C48-RP1|
|A1_WO_GRAPH|移除因果冲突图；固定规模随机替代|
|A2_WO_JOINT|移除多工序联合优化；执行真实IG|
|A3_WO_POLICY|移除学习型方案选择阈值；直接接受合格计划|
|A4_WO_RESERVATION|移除预约感知执行；普通环境精确匹配后回退IG|
|A5_WO_PPO|保留监督策略，移除后续PPO更新|

## 汇总

|方法|n|平均J|可行率|显式完成率|平均时间(s)|
|---|---:|---:|---:|---:|---:|
|A0_FULL|150|0.294027|1.000|1.000|6.505|
|A1_WO_GRAPH|150|3.466773|1.000|1.000|6.776|
|A2_WO_JOINT|150|3.487860|1.000|1.000|2.742|
|A3_WO_POLICY|150|0.294027|1.000|1.000|6.487|
|A4_WO_RESERVATION|150|3.428313|1.000|1.000|5.511|
|A5_WO_PPO|150|0.294027|1.000|1.000|6.487|

## 配对解释

A2是有意与IG等价的对照；A5只移除PPO后续更新，不能解释为无监督算法。所有失败或回退字段保留在原始JSONL中。首轮运行发现C50场景ID解析与proposal观测接口不兼容，已在不改变调度语义的前提下修复并重新完成900条记录；首轮原始错误另存为`ablation_results_900_pre_fix.jsonl`。

## 复现
```powershell
python scr/experiments/ppo_slr/run_p3_c51_mbpt_module_ablation.py --resume
python scr/experiments/ppo_slr/build_p3_c51_artifacts.py
```

