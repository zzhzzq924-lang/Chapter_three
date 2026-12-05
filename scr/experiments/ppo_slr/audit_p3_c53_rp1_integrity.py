"""P3-C53-RP1 integrity and GR-HM-PPO execution audit.

This audit is read-only with respect to the historical C53 results.  It never
regenerates a manifest or rewrites ``formal_results.jsonl``.  A regenerated
manifest is considered a different snapshot unless every scenario id matches.
"""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "p3_c53_hurink12_mbpt"
AUDIT = OUT / "rp1_integrity_audit"
RESULTS = OUT / "formal_results.jsonl"
MANIFEST = OUT / "hurink12_manifest.json"
SUMMARY = OUT / "formal_summary.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_jsonl(path: Path):
    rows, errors = [], []
    with path.open("r", encoding="utf-8") as fh:
        for line_no, line in enumerate(fh, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception as exc:
                errors.append({"line": line_no, "error": repr(exc)})
    return rows, errors


def main() -> None:
    AUDIT.mkdir(parents=True, exist_ok=True)
    rows, parse_errors = load_jsonl(RESULTS)
    manifest_parse_error = None
    manifest = None
    try:
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    except Exception as exc:
        manifest_parse_error = repr(exc)
    summary = json.loads(SUMMARY.read_text(encoding="utf-8"))
    scenarios = (manifest or {}).get("scenarios", [])
    result_ids = {str(r.get("scenario_id")) for r in rows}
    manifest_ids = {str(r.get("scenario_id")) for r in scenarios}
    by_method = Counter(str(r.get("method")) for r in rows)
    by_scenario = Counter(str(r.get("scenario_id")) for r in rows)
    gr = [r for r in rows if r.get("method") == "GR_HM_PPO"]
    ig = {str(r.get("scenario_id")): r for r in rows if r.get("method") == "IG"}

    # The runner's decision field is the only explicit execution signal in the
    # frozen rows.  A non-empty placement list is a proposal/plan payload, not
    # an execution count; this distinction is the purpose of this table.
    decision_rows = []
    for r in gr:
        sid = str(r.get("scenario_id"))
        decision = r.get("decision")
        placements = r.get("solver_plan_placements") or []
        ig_row = ig.get(sid, {})
        decision_rows.append(
            {
                "scenario_id": sid,
                "base_instance": r.get("base_instance"),
                "severity": r.get("severity"),
                "coupling_label": r.get("coupling_label"),
                "solver_status": r.get("solver_status"),
                "plan_mask": r.get("plan_mask"),
                "plan_probability": r.get("plan_probability"),
                "placement_count": len(placements),
                "proposal_payload_present": int(bool(placements)),
                "decision": decision,
                "plan_accepted": int(decision == "SOLVER_GUIDED_PLAN"),
                "plan_executed_and_valid": int(decision == "SOLVER_GUIDED_PLAN"),
                "fallback_ig_invalid_plan": int(decision == "FALLBACK_IG_INVALID_PLAN"),
                "policy_rejected_keep_ig": int(decision == "KEEP_IG_POLICY_REJECT"),
                "no_plan_keep_ig": int(decision == "KEEP_IG"),
                "J": r.get("J"),
                "IG_J": ig_row.get("J"),
                "IG_minus_plan_J": (
                    float(ig_row["J"]) - float(r["J"])
                    if ig_row.get("J") is not None and r.get("J") is not None and decision == "SOLVER_GUIDED_PLAN"
                    else None
                ),
                "feasible": int(bool(r.get("feasible"))),
                "truncated": int(bool(r.get("truncated"))),
                "steps": r.get("steps"),
                "runtime_seconds": r.get("runtime_seconds"),
            }
        )
    with (AUDIT / "gr_hm_ppo_decision_audit.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(decision_rows[0]) if decision_rows else ["scenario_id"])
        writer.writeheader()
        writer.writerows(decision_rows)

    # Classification evidence is deliberately taken from the frozen current
    # manifest only; it is not used to relabel the historical result rows.
    evidence = []
    for r in scenarios[:3]:
        cs = r.get("classification_summary") or {}
        evidence.append(
            {
                "scenario_id": r.get("scenario_id"),
                "base_instance": r.get("base_instance"),
                "severity": r.get("severity"),
                "coupling_label": r.get("coupling_label"),
                "source_operation_key": r.get("source_operation_key"),
                "mb_machine": (r.get("event") or {}).get("mb_event", {}).get("machine_id"),
                "pt_machine": (r.get("event") or {}).get("pt_event", {}).get("machine_id"),
                "direct_count": cs.get("direct_count"),
                "adjustable_count": cs.get("adjustable_count"),
                "scope_count": cs.get("scope_count"),
                "classification_rule": "composite-coupled iff len(adjustable_operations) > 1",
            }
        )
    with (AUDIT / "coupling_classification_evidence.csv").open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(evidence[0]) if evidence else ["scenario_id"])
        writer.writeheader()
        writer.writerows(evidence)

    file_hashes = {}
    for name in ("formal_results.jsonl", "hurink12_manifest.json", "hurink12_manifest_regenerated_536c1a08.json", "formal_summary.json", "pilot_results.json"):
        path = OUT / name
        if path.exists():
            file_hashes[name] = {"sha256": sha256(path), "bytes": path.stat().st_size}

    dcounts = Counter(r.get("decision") for r in gr)
    scounts = Counter(r.get("solver_status") for r in gr)
    placements = sum(len(r.get("solver_plan_placements") or []) for r in gr)
    audit_ready = bool(
        not parse_errors
        and manifest_parse_error is None
        and len(rows) == 960
        and len(result_ids) == 240
        and by_method == Counter({"IG": 240, "RS": 240, "Masked_DQN": 240, "GR_HM_PPO": 240})
        and len(scenarios) == 240
        and result_ids == manifest_ids
        and all(v == 4 for v in by_scenario.values())
    )
    report = {
        "status": "AUDIT_READY" if audit_ready else "NOT_AUDIT_READY",
        "historical_results": {
            "path": str(RESULTS),
            "sha256": file_hashes.get("formal_results.jsonl", {}).get("sha256"),
            "parsed_records": len(rows),
            "parse_errors": parse_errors,
            "unique_scenarios": len(result_ids),
            "method_counts": dict(by_method),
            "four_methods_per_scenario": all(v == 4 for v in by_scenario.values()),
        },
        "manifest": {
            "path": str(MANIFEST),
            "sha256": file_hashes.get("hurink12_manifest.json", {}).get("sha256"),
            "parse_error": manifest_parse_error,
            "scenario_count": len(scenarios),
            "result_manifest_id_intersection": len(result_ids & manifest_ids),
            "result_ids_missing_from_manifest": len(result_ids - manifest_ids),
            "manifest_ids_missing_from_results": len(manifest_ids - result_ids),
            "exact_match": result_ids == manifest_ids,
        },
        "hash_chain": {
            "formal_run_recorded_in_previous_report": "2e8ca473005ffbc636f350025b59420ca4939a2a4f53d12ea51ba20971a1db3e",
            "earlier_regenerated_hash_recorded_in_previous_report": "68d53741a52364c261f28c525b167840d0c240b03fa184269de8e32bbb6cc600",
            "current_manifest_sha256": file_hashes.get("hurink12_manifest.json", {}).get("sha256"),
            "formal_summary_manifest_sha256": summary.get("manifest_sha256"),
            "current_regenerated_copy_sha256": file_hashes.get("hurink12_manifest_regenerated_536c1a08.json", {}).get("sha256"),
            "note": "The 2e8ca and 68d537 files are not present locally; only their prior report claims are available. The current manifest and formal_summary both resolve to 536c1a08, but its scenario IDs do not match the historical results.",
        },
        "gr_hm_ppo_execution": {
            "records": len(gr),
            "solver_status_counts": dict(scounts),
            "plan_mask_one": sum(r.get("plan_mask") == 1 for r in gr),
            "proposal_payload_present": sum(bool(r.get("solver_plan_placements")) for r in gr),
            "placements_total": placements,
            "accepted_and_executed_valid": dcounts.get("SOLVER_GUIDED_PLAN", 0),
            "fallback_after_invalid_execution": dcounts.get("FALLBACK_IG_INVALID_PLAN", 0),
            "policy_rejected_keep_ig": dcounts.get("KEEP_IG_POLICY_REJECT", 0),
            "no_plan_keep_ig": dcounts.get("KEEP_IG", 0),
            "accepted_plan_mean_real_J_improvement": sum(float(r["IG_minus_plan_J"]) for r in decision_rows if r["IG_minus_plan_J"] is not None) / max(1, sum(r["IG_minus_plan_J"] is not None for r in decision_rows)),
            "interpretation": "The frozen row schema has no independent accepted/executed flag. Counts above use the runner's explicit decision field; placement_count is only a proposal payload count.",
        },
        "coupling_audit": {
            "current_manifest_label_counts": dict(Counter(r.get("coupling_label") for r in scenarios)),
            "generator_rule": "composite-coupled iff len(classification_summary.adjustable_operations) > 1",
            "evidence_file": str(AUDIT / "coupling_classification_evidence.csv"),
            "conclusion": "All current regenerated scenarios are independent because the classifier produced at most one adjustable operation; this is a generator/instance coverage limitation, not evidence that historical rows were coupled.",
        },
        "file_hashes": file_hashes,
    }
    (AUDIT / "audit_summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# P3-C53-RP1 正式实验归档与执行真实性审计

## 审计结论

**{report['status']}**。本地历史 `formal_results.jsonl` 可完整解析，但正式结果与当前可用 manifest 的场景 ID 零交集，因此当前状态不能标记为 `AUDIT_READY`，也不能用当前 manifest 重建历史事件。

## 1. 文件完整性

- `formal_results.jsonl`：{len(rows)} 条，解析错误 {len(parse_errors)} 条，SHA-256 `{file_hashes.get('formal_results.jsonl', {}).get('sha256')}`。
- 方法计数：{dict(by_method)}；唯一场景 {len(result_ids)}；每场景四算法：{all(v == 4 for v in by_scenario.values())}。
- 当前 `hurink12_manifest.json`：可解析，{len(scenarios)} 个场景，SHA-256 `{file_hashes.get('hurink12_manifest.json', {}).get('sha256')}`。
- 结果/当前 manifest 交集：{len(result_ids & manifest_ids)}；结果缺失于 manifest：{len(result_ids - manifest_ids)}；manifest 缺失于结果：{len(manifest_ids - result_ids)}。

因此，960 条结果本身完整，但不能证明其与当前 manifest 一一对应。

## 2. Manifest 版本链

|来源|SHA-256|可否由本地文件复核|
|---|---|---|
|正式运行记录（历史报告记载）|`2e8ca473...`|否|
|此前重新生成记录（历史报告记载）|`68d53741...`|否|
|当前 `hurink12_manifest.json`|`{file_hashes.get('hurink12_manifest.json', {}).get('sha256')}`|是|
|`formal_summary.json` 中的 manifest_sha256|`{summary.get('manifest_sha256')}`|是|

当前 manifest 与 summary 一致，但其 ID 不匹配历史结果；甘特图不能声称 `manifest_id_exact_match=true`。

## 3. GR-HM-PPO实际决策审计

|项目|数量|
|---|---:|
|GR-HM-PPO记录|{len(gr)}|
|`plan_mask=1`|{sum(r.get('plan_mask') == 1 for r in gr)}|
|非空计划载荷|{sum(bool(r.get('solver_plan_placements')) for r in gr)}|
|计划工序位置总数|{placements}|
|明确接受并执行且最终有效|{dcounts.get('SOLVER_GUIDED_PLAN', 0)}|
|执行失败后回退 IG|{dcounts.get('FALLBACK_IG_INVALID_PLAN', 0)}|
|策略拒绝并保留 IG|{dcounts.get('KEEP_IG_POLICY_REJECT', 0)}|
|无计划直接保留 IG|{dcounts.get('KEEP_IG', 0)}|

`INTERFACE_BLOCKED` 共 {scounts.get('INTERFACE_BLOCKED', 0)} 条，`NO_STRICT_IMPROVEMENT` 共 {scounts.get('NO_STRICT_IMPROVEMENT', 0)} 条。`solver_plan_placements` 只是计划载荷，不能直接计为执行次数。本审计使用结果行中明确的 `decision` 字段统计执行；逐场景明细见 `gr_hm_ppo_decision_audit.csv`。

## 4. 复合扰动分类

当前 manifest 的分类规则是：`len(adjustable_operations) > 1` 才标记 `composite-coupled`。当前240个重新生成场景均为 `composite-independent`，说明本次生成实例的可调整范围没有形成共享机器/后继传播的多工序作用域。三个代表性场景证据见 `coupling_classification_evidence.csv`。

这不是对历史正式结果的重新标注；如果需要真实耦合场景，应另立 RP2，重新冻结事件与结果。

## 5. 保留与建议

未修改历史 `formal_results.jsonl`、成熟模型或C50/C51/C52资产。当前结论为 `NOT_AUDIT_READY`。在恢复正式运行时的原始 manifest 快照或重新运行一套明确标记为 C53-RP1-rerun 的实验前，不应将本批结果用于论文中宣称“事件与指标已完全一一对应”。

输出文件：`audit_summary.json`、`gr_hm_ppo_decision_audit.csv`、`coupling_classification_evidence.csv`。
"""
    (AUDIT / "P3_C53_RP1_DATA_INTEGRITY_AND_EXECUTION_AUDIT_REPORT.md").write_text(md, encoding="utf-8")
    print(json.dumps({"status": report["status"], "records": len(rows), "result_manifest_exact_match": result_ids == manifest_ids, "audit_dir": str(AUDIT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
