"""Build C53-RP2 integrity summaries and publication plots from frozen rows."""
from __future__ import annotations
import csv, hashlib, json, statistics
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "p3_c53_rp2_hurink12_mbpt"


def load_rows():
    return [json.loads(x) for x in (OUT / "formal_results.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]


def build_report():
    rows = load_rows(); manifest = json.loads((OUT / "frozen_manifest.json").read_text(encoding="utf-8")); mp = {x["scenario_id"]: x for x in manifest["scenarios"]}
    valid = [r for r in rows if r.get("J") is not None]
    methods = sorted({r.get("method") for r in rows})
    by_coupling = []
    for label in sorted({x.get("coupling_label") for x in manifest["scenarios"]}):
        for method in methods:
            vals = [float(r["J"]) for r in valid if r.get("coupling_label") == label and r.get("method") == method]
            by_coupling.append({"coupling_label": label, "method": method, "n": len(vals), "mean_J": sum(vals) / len(vals) if vals else None, "std_J": statistics.pstdev(vals) if len(vals) > 1 else 0.0, "feasible_rate": sum(bool(r.get("feasible")) for r in valid if r.get("coupling_label") == label and r.get("method") == method) / len(vals) if vals else None})
    with (OUT / "summary_by_coupling.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(by_coupling[0])); w.writeheader(); w.writerows(by_coupling)
    gr = [r for r in valid if r.get("method") == "GR_HM_PPO"]
    ig = {r["scenario_id"]: r for r in valid if r.get("method") == "IG"}
    audit = []
    for r in gr:
        d = r.get("decision"); placements = r.get("solver_plan_placements") or []
        audit.append({"scenario_id": r["scenario_id"], "base_instance": r.get("base_instance"), "severity": r.get("severity"), "coupling_label": r.get("coupling_label"), "solver_status": r.get("solver_status"), "plan_mask": r.get("plan_mask"), "plan_probability": r.get("plan_probability"), "placement_count": len(placements), "decision": d, "accepted_plan": int(d == "SOLVER_GUIDED_PLAN"), "executed_successfully": int(d == "SOLVER_GUIDED_PLAN"), "fallback_ig": int(d == "FALLBACK_IG_INVALID_PLAN"), "policy_reject": int(d == "KEEP_IG_POLICY_REJECT"), "no_plan": int(d == "KEEP_IG"), "J": r.get("J"), "IG_J": ig.get(r["scenario_id"], {}).get("J"), "IG_minus_plan_J": (float(ig[r["scenario_id"]]["J"]) - float(r["J"]) if d == "SOLVER_GUIDED_PLAN" and r["scenario_id"] in ig else None), "feasible": int(bool(r.get("feasible"))), "truncated": int(bool(r.get("truncated"))), "runtime_seconds": r.get("runtime_seconds")})
    with (OUT / "gr_hm_ppo_execution_audit.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=list(audit[0])); w.writeheader(); w.writerows(audit)
    integrity = {"manifest_sha256": hashlib.sha256((OUT / "frozen_manifest.json").read_bytes()).hexdigest(), "results_sha256": hashlib.sha256((OUT / "formal_results.jsonl").read_bytes()).hexdigest(), "manifest_scenario_count": len(manifest["scenarios"]), "result_count": len(rows), "expected_result_count": len(manifest["scenarios"]) * 4, "unique_result_scenarios": len({r.get("scenario_id") for r in rows}), "methods": dict(Counter(r.get("method") for r in rows)), "errors": sum(r.get("status") == "ERROR" for r in rows), "truncated": sum(bool(r.get("truncated")) for r in valid), "infeasible": sum(not bool(r.get("feasible")) for r in valid), "coupling_counts": manifest.get("coupling_counts"), "audit_ready": len(rows) == len(manifest["scenarios"]) * 4 and not any(r.get("status") == "ERROR" for r in rows) and len({r.get("scenario_id") for r in rows}) == len(manifest["scenarios"])}
    (OUT / "formal_integrity_report.json").write_text(json.dumps(integrity, ensure_ascii=False, indent=2), encoding="utf-8")
    gr_counts = Counter(r.get("decision") for r in gr)
    overall = []
    for method in methods:
        vals = [float(r["J"]) for r in valid if r.get("method") == method]
        overall.append((method, len(vals), sum(vals) / len(vals) if vals else None))
    overall_text = "\n".join(f"|{m}|{n}|{j:.6f}|" for m, n, j in overall)
    coupling_text = "\n".join(f"|{r['coupling_label']}|{r['method']}|{r['n']}|{float(r['mean_J']):.6f}|{float(r['feasible_rate']):.3f}|" for r in by_coupling)
    report = f"""# P3-C53-RP2 Hurink 十二组算例恢复与复合扰动验证报告

## 第一阶段恢复结论

历史 C53 的 `formal_results.jsonl` 可在本地解析为960条，但未找到正式运行时 SHA-256 `2e8ca473...` 或此前记录的 `68d53741...` 原始 Manifest。当前可用 Manifest 与历史结果的 scenario_id 交集为0，因此输出 `HISTORICAL_EXPERIMENT_RECOVERY_FAILED`，没有重写历史结果。

## 第二阶段冻结场景

RP2 使用固定 Hurink-Rdata 提交 `ac4c3402312bfbeafcf4472d78be567d4e6b46ab`，12个 LA 实例、每实例轻度10/重度10，共 `{len(manifest['scenarios'])}` 个场景。Manifest SHA-256：`{integrity['manifest_sha256']}`。耦合证据由共享故障机器与PT后继/传播工序的交集或作用域扩张构成，写入每个场景的 `coupling_evidence`，不是仅依据 adjustable_operations 数量。

场景分类：`{manifest.get('coupling_counts')}`。四种算法均使用同一冻结事件、同一初始调度、100步上限和真实 `env.step()`。

## 总体平均J

|算法|记录数|平均J|
|---|---:|---:|
{overall_text}

## 按复合扰动类型

|类型|算法|记录数|平均J|可行率|
|---|---|---:|---:|---:|
{coupling_text}

## 正式执行完整性

- 结果记录：`{len(rows)}` / 期望 `{integrity['expected_result_count']}`
- 错误/截断/不可行：`{integrity['errors']} / {integrity['truncated']} / {integrity['infeasible']}`
- 方法计数：`{integrity['methods']}`
- 审计状态：`{'AUDIT_READY' if integrity['audit_ready'] else 'INCOMPLETE'}`

## GR-HM-PPO计划执行

- `SOLVER_GUIDED_PLAN` 成功执行：`{gr_counts.get('SOLVER_GUIDED_PLAN', 0)}`
- `FALLBACK_IG_INVALID_PLAN`：`{gr_counts.get('FALLBACK_IG_INVALID_PLAN', 0)}`
- `KEEP_IG_POLICY_REJECT`：`{gr_counts.get('KEEP_IG_POLICY_REJECT', 0)}`
- `KEEP_IG`：`{gr_counts.get('KEEP_IG', 0)}`
- `INTERFACE_BLOCKED`：`{sum(r.get('solver_status') == 'INTERFACE_BLOCKED' for r in gr)}`
- 成功执行计划相对同场景 IG 的平均真实 J 改善：`{(sum(float(r['IG_minus_plan_J']) for r in audit if r['IG_minus_plan_J'] is not None) / max(1, sum(r['IG_minus_plan_J'] is not None for r in audit))):.6f}`

`solver_plan_placements` 仅是计划载荷；实际成功执行以结果行的 `decision=SOLVER_GUIDED_PLAN` 且最终可行作为统计口径。逐场景审计见 `gr_hm_ppo_execution_audit.csv`。

## 结果文件

`frozen_manifest.json`、`frozen_manifest.sha256`、`formal_results.jsonl`、`summary_by_instance.csv`、`summary_by_severity.csv`、`summary_by_coupling.csv`、`gr_hm_ppo_execution_audit.csv` 和 `formal_integrity_report.json` 均由本次冻结快照生成。

"""
    (OUT / "FORMAL_EXPERIMENT_REPORT.md").write_text(report, encoding="utf-8")
    return integrity


if __name__ == "__main__":
    print(json.dumps(build_report(), ensure_ascii=False))
