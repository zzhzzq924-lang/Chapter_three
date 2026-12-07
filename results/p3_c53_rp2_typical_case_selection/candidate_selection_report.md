# P3-C53-RP3 典型案例筛选报告

筛选仅读取 RP2 冻结 Manifest、正式 JSONL 和执行审计，不重新运行算法。

## 硬性筛选

- coupling_label 必须为 composite-coupled；
- GR-HM-PPO decision=SOLVER_GUIDED_PLAN、可行、未截断、审计 accepted_plan=1 且 executed_successfully=1；
- 通过相同 scenario_id 对齐 IG 与 GR-HM-PPO；
- 记录实际变更工序数量、机器改派和相对 J 改善。

## 前三候选

|排名|场景|实例|工序数|IG J|GR-HM-PPO J|改善比例|变更工序|机器改派|评分|
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
|1|p3c53rp2_la16_heavy_13_54bd079eba|LA16|100|10.614000|0.342000|96.78%|10|1|270.71|
|2|p3c53rp2_la16_light_01_6f2572ab4e|LA16|100|8.351000|0.275000|96.71%|8|1|260.68|
|3|p3c53rp2_la23_heavy_15_0964aa8195|LA23|150|8.382000|0.690000|91.77%|19|3|257.71|

## 最终推荐：p3c53rp2_la16_heavy_13_54bd079eba

推荐理由：在满足真实耦合、成功协同计划执行和明显 J 改善的候选中，工序规模位于 50—150 的可读范围，PT 源、故障窗口和后继传播链均可直接标注，同时存在多道时间调整工序及至少一道机器改派工序。

完整数据见 `selected_case_metadata.json`、`selected_case_schedules.json`、`highlight_operations.csv` 和 `gantt_drawing_guide.md`。
