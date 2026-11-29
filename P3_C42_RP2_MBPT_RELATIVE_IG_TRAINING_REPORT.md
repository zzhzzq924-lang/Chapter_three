# P3-C42-RP2：MB+PT Relative-IG逐函数修复、训练与真实评价报告

## 1. 结论

本轮已按工单完成源码替换、全210状态重建、固定60对100步gold、统一父事件族留出、两阶段监督训练、9类自动化测试和固定10个MB+PT开发场景的100步真实评价。实现验收通过，但性能验收未通过。

RP2在10个开发场景的平均J为 **18.247600**，明显劣于IG的 **3.435000**；8个coupled为13.332375，2个independent为37.908500。10/10调度均通过物理校验、无截断，因此劣化不是补全或不可行造成，而是收益头错误接受有害Residual。预注册的开发动作复核对14次实际Residual进行同状态双分支验证，结果为0次有益、14次有害。

## 2. 逐函数修复

### Dataset

新增`p3_c42_rp2_dataset.py`：

- `replay_states()`按scenario/state_step沿IG精确重放全部210状态，检查实际step、IG索引和状态fingerprint。
- `enumerate_legal_rows()`以observation中的Operator/Candidate/原flat映射为唯一依据，验证往返映射、动作语义、目标机器、合法mask及重复映射。
- 通过严格下一状态fingerprint过滤191条真正等价动作；另有19条合法候选缺历史代理标签，保留为unlabeled而非伪造负样本。
- 生成210条`state_manifest.jsonl`和506条`candidate_labels.jsonl`。重建后仍为62个proxy-positive状态、148个proxy-no-positive状态。
- `parent_composite_id()`拒绝legacy manifest中包含duration/rho/seed的伪父族ID，恢复10个物理父事件族。训练8族、验证2族，交集为0。
- `sampling_weights()`采用equal-MK/equal-family/equal-state权重。由于MK02--MK06各只有一个物理父族，无法同时覆盖train/validation，已如实记录。

### Gold标签

在观察gold结果前冻结60对计划。MK04只有8条满足条件，故确定性跨MK补足2条，最终MK01--MK06为12/10/10/8/10/10；train/validation为44/16。

60/60双分支均显式完成、未截断、物理可行。代理/gold符号矩阵：

| 代理→Gold | 数量 |
|---|---:|
| negative→negative | 29 |
| positive→positive | 23 |
| equal→equal | 2 |
| equal→positive | 1 |
| positive→negative | 2 |
| negative→positive | 3 |

MAE为0.264468。Gold覆盖同一动作的proxy标签；其他proxy权重0.25，gold权重1.0，unknown不参与监督。

### Selector

新增`p3_c42_rp2_selector.py`：

- `score_candidates()`先枚举并评分全部合法非等价Residual，不再调用旧V2 argmax后只检查一个动作。
- gain head输入冻结global embedding、真实Operator/Candidate特征及可微层级log-prob；训练路径未detach。
- IG为独立gain=0锚点。所有预测收益不超过1e-6时选IG；否则按预测gain、层级概率、flat ID稳定排序。
- 推断执行真实原flat，记录全部候选分数；独立Risk Gate未参与本轮Actor-only评价。

### Train

新增`run_p3_c42_rp2_train.py`：

- `build_losses()`实际实现listwise IG锚点、SmoothL1 gain、符号BCE、跨Operator pair和同Operator Candidate pair；unknown被mask。
- Stage 1共8 epoch、48次optimizer step，仅Candidate scorer和gain head更新；Operator/global/gate/value保持不变。
- Stage 2共12 epoch上限，patience=3，实际29次optimizer step；解冻Operator scorer、Candidate scorer、candidate encoder、residual head及gain head。
- Adam lr=1e-4、batch=32、seed=735。每epoch按固定平衡权重重采样，验证集不重采样。
- best-val为全局epoch 10，而不是最后一轮。冻结模块前后哈希一致：`468b87c7...f21b159b`。

验证集48状态的最终指标：gold gain MAE=0.321780、positive precision=0.500、recall=0.600、最佳动作命中=0.354167、IG正确保留率=0.434783、Operator准确率=0.680、Candidate准确率=0.280。Candidate泛化仍是主要弱点。

## 3. Checkpoint身份

- source V2 state_dict hash：`9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd`
- RP2 state_dict hash：`2f560571d67d6edaeee5e1f92635732b5e28313cf91d608b7369b7b0a5326619`
- checkpoint文件SHA-256：`f60d3ebacbb47cf020a41171b8b5c5730dfc9c0a5f268ef06d7b695fe15f9dca`
- selected epoch：10

评价前已从保存文件strict reload；base64往返后文件SHA一致，RP2 hash与source V2不同。

## 4. 九类自动化测试

`tests/test_p3_c42_rp2.py`九项全部实际通过：

1. 旧argmax为负但B/C为正时，全候选均被评分且选择C。
2. 全部非正时返回IG；非法/等价高分动作不能被选。
3. 非连续原flat、Operator/Candidate和目标机器往返一致。
4. listwise/cross-op/within-op实际构造、unknown屏蔽、反向梯度有效。
5. 同父族变体零泄漏，两个head共享split，权重归一。
6. Stage 1/2梯度与冻结模块不变，validate和best metric实际调用。
7. 真实训练环境100步双分支、前缀、显式完成/截断语义校验。
8. checkpoint strict load、文件/state_dict/source三种hash区分。
9. 至少一条真实训练状态全部合法候选均被评分且执行动作合法。

机器可读证据：`test_results.json`；完整输出：`test_results.log`。

## 5. 固定10场景100步真实评价

| 方法 | 全部10平均J | Coupled 8平均J | Independent 2平均J | 优/平/差（对IG） | 可行 | 截断 |
|---|---:|---:|---:|---:|---:|---:|
| IG | 3.435000 | 3.379625 | 3.656500 | 0/10/0 | 10/10 | 0 |
| 原V2 | 6.881200 | 7.674875 | 3.706500 | 0/1/9 | 10/10 | 0 |
| 旧C42 | 5.907600 | 6.457875 | 3.706500 | 0/4/6 | 10/10 | 0 |
| RP1 | 6.859400 | 7.647625 | 3.706500 | 0/3/7 | 10/10 | 0 |
| **RP2** | **18.247600** | **13.332375** | **37.908500** | **0/2/8** | **10/10** | **0** |

RP2共执行191次IG、36次非等价Residual。逐场景结果：

| 场景 | 类型 | IG J | RP2 J | ΔJ | IG/Residual次数 |
|---|---|---:|---:|---:|---:|
| mk07...1149 | coupled | 0.251 | 19.585 | +19.334 | 1/3 |
| mk07...1150 | coupled | 0.252 | 19.586 | +19.334 | 1/3 |
| mk07...1151 | coupled | 0.255 | 19.589 | +19.334 | 1/3 |
| mk07...1152 | coupled | 0.251 | 21.653 | +21.402 | 1/3 |
| mk08...1153 | coupled | 5.068 | 5.177 | +0.109 | 43/1 |
| mk08...1154 | coupled | 6.507 | 6.507 | 0 | 44/0 |
| mk08...1155 | coupled | 9.385 | 9.385 | 0 | 44/0 |
| mk08...1156 | coupled | 5.068 | 5.177 | +0.109 | 43/1 |
| mk07...9510 | independent | 2.171 | 58.405 | +56.234 | 1/20 |
| mk08...9501 | independent | 5.142 | 17.412 | +12.270 | 12/2 |

RP2推断合计127.042秒，IG合计37.311秒。额外开销主要来自严格等价检查与全候选评分。

## 6. 根因与停止结论

RP2不再存在“只评分旧V2单一提案”的实现缺陷，Operator/Candidate也真实获得梯度。然而独立父族验证仍显示Candidate准确率仅0.28、IG保留率仅0.435。开发集中预注册复核的14次实际Residual全部为真实负收益，证明劣化直接来自gain泛化和Candidate排序误判，而非候选非法、环境截断或物理约束失败。

因此：实现完整，但性能不达标。本轮停止，不启动长期PPO或Risk Gate训练，不以回退IG伪装性能提升。后续若继续，应优先提高真实gold在更多父事件/机器目标上的覆盖并改进Candidate收益特征；在此之前不应扩大训练轮数。

## 7. 复现命令

```powershell
python -m unittest tests.test_p3_c42_rp2 -v
python scr/experiments/ppo_slr/p3_c42_rp2_dataset.py
python scr/experiments/ppo_slr/run_p3_c42_rp2_train.py
python scr/experiments/ppo_slr/run_p3_c42_rp2_dev_100.py
python scr/experiments/ppo_slr/run_p3_c42_rp2_action_diagnostics.py
```

全流程未访问MK09--MK10，未修改成熟2.99模型、原目标J、物理约束、旧V2/C42/RP1或历史结果。

