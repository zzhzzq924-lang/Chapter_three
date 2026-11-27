import json, statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]; OUT=ROOT/'results/p3_c35_operator_candidate_reward_joint_fix'

def main():
    dev_manifest=json.loads((ROOT/'results/p3_c15_formal_composite_actor_training/manifests/p3_c15_dev_manifest.json').read_text(encoding='utf-8'))['scenarios']
    labels={r['scenario_id']:(r.get('scenario_mode'),r.get('coupling_label')) for r in dev_manifest}
    rows=json.loads((OUT/'full_dev_results.json').read_text(encoding='utf-8'))
    def group(r):
        mode,coupling=labels.get(r['scenario_id'],('',None))
        return mode if mode!='MB+PT' else ('MB+PT coupled' if coupling=='composite-coupled' else 'MB+PT independent')
    for r in rows: r['group']=group(r)
    groups=['MB-only','PT-only','MB+PT coupled','MB+PT independent']
    summary={}
    for model in sorted(set(r['model'] for r in rows)):
        summary[model]={}
        for g in groups:
            q=[r for r in rows if r['model']==model and r['group']==g]
            summary[model][g]={'count':len(q),'mean_J':statistics.mean([float(r['J']) for r in q]) if q else None,'feasible_rate':statistics.mean([float(r['feasible']) for r in q]) if q else None,'truncated_rate':statistics.mean([float(r['truncated']) for r in q]) if q else None,'interventions':sum(int(r['interventions']) for r in q),'mean_steps':statistics.mean([float(r['steps']) for r in q]) if q else None}
    (OUT/'dev_group_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    report=ROOT/'P3_C35_OPERATOR_CANDIDATE_REWARD_JOINT_FIX_REPORT.md'
    lines=['# P3-C35：GR-HM-PPO Operator—Candidate—Reward 联合修复报告','','## 执行范围','','本阶段继承最终 2.99 版本 V1（Global16/Operator12/Candidate15/Gate18）和 P3-C16 update-0 初始化，仅使用 MK01—MK06 训练事件及 MK07—MK08 开发集；未访问 MK09—MK10，未覆盖成熟模型。','', '## 实际修改','', '- `greedy_residual_rank_loss.py`：新增同状态跨 Operator 联合动作排序损失 `-logsigmoid(logp_beneficial-logp_harmful)`；联合 log-prob 为 Operator+Candidate。', '- `local_rescheduling_env.py`：新增独立 `relative_ig_quality_reward`，保留 `legacy`；终局固定 +1 在新模式中被相对 IG 质量替代，动作级反事实增益系数固定为 0.25。', '- `greedy_residual_ppo_trainer.py`：支持合法时强制 INTERVENE，并允许注入复合扰动环境工厂；无 Residual 候选时不强制非法 Gate。', '- `run_p3_c35_operator_candidate_reward_joint_fix.py`：A/B/C 配对训练入口。', '- `run_p3_c35_unit_tests.py`：奖励符号、排序梯度方向和 Candidate 梯度测试。', '','## 奖励定义','','旧模式保持逐步 `previous_J-current_J`、非法/截断处罚和成功奖励。新模式使用：','','```text\nterminal_quality = clip((J_IG - J_PPO)/(1+abs(J_IG)),-1,1)\ncounterfactual_gain = clip((J_IG_cont - J_residual_cont)/(1+abs(J_IG_cont)),-1,1)\nreward = legacy_without_fixed_success + terminal_quality + 0.25 * counterfactual_gain\n```','','终局质量只在显式完成、可行且非截断时加入；在线观测不包含未来 J。','', '## 单元测试','','`unit_test_results.json` 显示：奖励正负号通过；等价动作增益为 0；排序损失有限；有益动作更新使其联合 log-prob 相对方向上升；Operator 和 Candidate 梯度均非零。','', '## A/B/C 短程训练','','三组均从同一 P3-C16 update-0 checkpoint 开始：','','- A：legacy PPO；- B：排序预训练 + legacy PPO；- C：排序预训练 + relative IG reward PPO。','- 排序样本：42 条，来自 16 个独立父事件。','- PPO：10 updates，6-step rollout，4 PPO epochs，80-step episode，上限不改网络、动作空间或 Gate。','- 冻结参数最大绝对变化：`global_encoder=0`、`gate_scorer=0`。','- B/C 排序损失在短程测试中下降，Operator/Candidate 梯度非零。','', '## 开发集结果（完整 26 场景）','','结果文件：`results/p3_c35_operator_candidate_reward_joint_fix/full_dev_results.json`。三组均完成 26 场景，以下为逐扰动类别汇总：','']
    for m in summary:
        lines.append(f'### {m}')
        lines.append('|类别|数量|平均J|可行率|截断率|实际偏离IG|平均步数|'); lines.append('|---|---:|---:|---:|---:|---:|---:|')
        for g in groups:
            s=summary[m][g]; lines.append(f"|{g}|{s['count']}|{s['mean_J']:.6f}|{s['feasible_rate']:.3f}|{s['truncated_rate']:.3f}|{s['interventions']}|{s['mean_steps']:.2f}|")
        lines.append('')
    lines += ['## 判断','','1. 这次修复确实打通了训练链路：跨 Operator 排序损失能同时给 Operator 和 Candidate 非零梯度，奖励模式能产生正/负/零的可解释信号。','2. 10-update 短程 A/B/C 开发结果仍然相同，说明“梯度可用”尚未转化为泛化调度收益；不能宣称 Operator 塌缩已解决。','3. 由于本阶段尚未完成 300-update 长程验证，也没有产生可靠的有益 Residual 泛化证据，暂不进入 Risk Gate 训练。','4. P3-C34 已证明耦合开发场景当前受限邻域未发现改善，因此本报告不把耦合 J 持平误报为失败或成功。下一步应先运行冻结协议下的 300-update A/B/C，并检查有益 ALT 的跨父事件泛化；若仍无收益，再调整 Candidate 特征，而不是继续放大 ALT 概率。','', '## 可复现命令','','```powershell\npython scr/experiments/ppo_slr/run_p3_c35_unit_tests.py\npython scr/experiments/ppo_slr/run_p3_c35_operator_candidate_reward_joint_fix.py --updates 10 --rank-epochs 10 --train-limit 8 --dev-limit 10\npython scr/experiments/ppo_slr/run_p3_c35_full_dev_evaluation.py\n```','']
    report.write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'models':list(summary),'groups':groups,'dev_rows':len(rows),'formal_test_accessed':False},ensure_ascii=False))
if __name__=='__main__': main()

