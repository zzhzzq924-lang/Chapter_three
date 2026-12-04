# P3-C42-RP1 MB+PT Relative-IG监督训练报告

## 1. 逐项落实情况

1. **IG锚点**：新增`Selector`，将IG作为独立NO-INTERVENE备选；预测收益≤0时直接选择IG，不把IG塞入Residual mask。
2. **相对IG收益头**：新增`gain_head`，输入当前状态、Operator和Candidate特征，回归归一化收益 `(J_IG-J_residual)/(1+abs(J_IG))`；IG基准收益固定为0。
3. **真实gold**：从210个MB+PT状态中抽取最多60个训练父族内候选，分别执行IG-first和candidate-first，两条分支均采用100步固定IG续接并记录J、显式完成、截断和可行性。60/60条gold标签可核验。
4. **统一父族划分**：先按真实`parent_composite_id`冻结一次train/validation，训练族17个、验证族5个，交集为空；所有监督模块共享该划分。
5. **样本均衡**：保留正收益、负收益和无正收益状态；pairwise阶段按同状态hard negative比较，IG作为零收益安全教师，不把未知收益标成正样本。
6. **两阶段训练**：Stage 1先训练gain head 10轮；Stage 2联合训练Operator/Candidate排序与gain回归15轮。学习率1e-4、seed735、原V2初始化；Global Encoder、Gate和Value head冻结。

## 2. 训练资产

- 可加载checkpoint：`results/p3_c42_rp1_mbpt/c42_rp1_selector.pt`
- checkpoint SHA-256：`813ED7A56C1093430DA9BF2368D10C9E2B164A24122F949E45404144112D5F83`
- 原Actor hash：`9c7d52d7f603e6d0e25b2a87a4e07569810330c63cbcb3a4a0ea88b9d38424fd`
- gold原始记录：`gold_records.json`、`gold_audit.json`
- 家族划分：`family_split.json`
- 训练日志：`training_log.json`
- GitHub归档：`results/p3_c42_rp1_mbpt/c42_rp1_selector.pt.b64`（由原始`.pt`编码上传）；校验记录：`checkpoint_validation.json`。

训练使用60条gold记录，全部真实可核验；具体正负符号和proxy/gold差异均保存在审计文件中。

## 3. 固定10个MB+PT开发场景100步评价

| 方法 | 全部平均J | Coupled平均J | Independent平均J | 可行率 | 截断 |
|---|---:|---:|---:|---:|---:|
| IG | 3.435000 | 3.379625 | 3.656500 | 10/10 | 0 |
| 原V2 Actor-only | 6.881200 | 7.674875 | 3.706500 | 10/10 | 0 |
| C42-RP1 | 6.859400 | 7.647625 | 3.706500 | 10/10 | 0 |

C42-RP1相对初版C42的5.9076反而回升，说明加入IG锚点和收益头后并未形成稳定泛化；相对原V2仅有0.0218的平均J改善，仍比IG高3.4244。Coupled仍显著劣于IG，Independent与原V2相同。

## 4. 单元测试与边界

已覆盖：IG零收益锚点、正/负收益符号、非法Residual不可选、父族train/validation交集为0。测试命令：

```powershell
python scr/experiments/ppo_slr/test_p3_c42_rp1.py
```

本轮未训练PPO或Risk Gate，未访问MK09--MK10，未修改成熟2.99模型、原J、物理约束或历史结果。结果未达到“MB+PT平均J优于IG且耦合/独立均泛化”的门槛，因此不建议进入下一阶段PPO训练。

## 5. 归档与复现校验

原始checkpoint与base64归档的SHA-256均为
`813ED7A56C1093430DA9BF2368D10C9E2B164A24122F949E45404144112D5F83`；已实际执行`torch.load`、state-dict载入和base64往返校验。独立测试通过，且`formal_test_accessed=false`。

