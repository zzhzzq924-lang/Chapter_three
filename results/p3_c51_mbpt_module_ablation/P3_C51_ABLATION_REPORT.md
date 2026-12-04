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

## 按扰动耦合标签

|标签|方法|n|平均J|
|---|---|---:|---:|
|composite-coupled|A0_FULL|26|0.327615|
|composite-coupled|A1_WO_GRAPH|26|2.109692|
|composite-coupled|A2_WO_JOINT|26|2.141808|
|composite-coupled|A3_WO_POLICY|26|0.327615|
|composite-coupled|A4_WO_RESERVATION|26|2.141808|
|composite-coupled|A5_WO_PPO|26|0.327615|
|composite-independent|A0_FULL|124|0.286984|
|composite-independent|A1_WO_GRAPH|124|3.751323|
|composite-independent|A2_WO_JOINT|124|3.770097|
|composite-independent|A3_WO_POLICY|124|0.286984|
|composite-independent|A4_WO_RESERVATION|124|3.698065|
|composite-independent|A5_WO_PPO|124|0.286984|

## 运行时分支统计

```json
{
  "method_counts": {
    "A2_WO_JOINT": 150,
    "A3_WO_POLICY": 150,
    "A0_FULL": 150,
    "A1_WO_GRAPH": 150,
    "A4_WO_RESERVATION": 150,
    "A5_WO_PPO": 150
  },
  "plan_mask_counts": {
    "0": 178,
    "1": 722
  },
  "fallback_counts": {
    "joint_disabled": 150,
    "": 530,
    "exact_semantic_move_unavailable": 75,
    "exact_spec_unavailable": 135,
    "invalid_plan": 10
  },
  "total": 900
}
```

## 解释与限制

A1/A2/A4的J明显高于完整方法，且配对差异为正，说明在这组固定场景中图选择、联合计划与预约执行均与低J结果相关。A3/A5与A0完全相同，结合fallback/plan日志只能说明本实现下这些移除路径没有改变最终执行结果，不能单独证明模块无效。所有结论限于C50固定MB+PT manifest；未外推到MK09–MK10以外的数据。

## 配对解释

A2是有意与IG等价的对照；A5只移除PPO后续更新，不能解释为无监督算法。所有失败或回退字段保留在原始JSONL中。首轮运行发现C50场景ID解析与proposal观测接口不兼容，已在不改变调度语义的前提下修复并重新完成900条记录；首轮原始错误另存为`ablation_results_900_pre_fix.jsonl`。

## 复现
```powershell
python scr/experiments/ppo_slr/run_p3_c51_mbpt_module_ablation.py --resume
python scr/experiments/ppo_slr/build_p3_c51_artifacts.py
```

