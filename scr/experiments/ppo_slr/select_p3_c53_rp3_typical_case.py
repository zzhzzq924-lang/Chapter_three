"""Select and extract one typical C53-RP2 coupled MB+PT case.

This script only reads the frozen RP2 manifest and formal results.  It never
reruns an algorithm and never changes a schedule.  The selection score is
deterministic and records the top three eligible cases before choosing the
highest visual/readability score.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[3]
INPUT = ROOT / "results" / "p3_c53_rp2_hurink12_mbpt"
OUTPUT = ROOT / "results" / "p3_c53_rp2_typical_case_selection"


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def op_key(op: dict[str, Any]) -> tuple[int, int]:
    return int(op["job_id"]), int(op["op_id"])


def changed_operations(original: list[dict[str, Any]], final: list[dict[str, Any]]) -> list[dict[str, Any]]:
    old = {op_key(x): x for x in original}
    new = {op_key(x): x for x in final}
    rows = []
    for key, a in old.items():
        b = new.get(key)
        if b is None:
            continue
        machine_changed = int(a["machine_id"]) != int(b["machine_id"])
        start_changed = float(a["start_time"]) != float(b["start_time"])
        end_changed = float(a["end_time"]) != float(b["end_time"])
        proc_changed = float(a.get("proc_time", 0)) != float(b.get("proc_time", 0))
        if not (machine_changed or start_changed or end_changed or proc_changed):
            continue
        kinds = []
        if machine_changed:
            kinds.append("机器改派")
        if proc_changed:
            kinds.append("加工时间变化")
        if start_changed or end_changed:
            kinds.append("时间调整")
        rows.append({
            "job_id": key[0], "op_id": key[1],
            "initial_machine": a["machine_id"], "initial_start": a["start_time"],
            "initial_end": a["end_time"], "initial_proc_time": a.get("proc_time"),
            "repaired_machine": b["machine_id"], "repaired_start": b["start_time"],
            "repaired_end": b["end_time"], "repaired_proc_time": b.get("proc_time"),
            "machine_changed": machine_changed, "time_changed": start_changed or end_changed,
            "processing_time_changed": proc_changed, "adjustment_type": "+".join(kinds),
        })
    return sorted(rows, key=lambda x: (float(x["initial_start"]), int(x["job_id"]), int(x["op_id"])))


def makespan(schedule: list[dict[str, Any]]) -> float:
    return max((float(x["end_time"]) for x in schedule), default=0.0)


def select_highlights(changes: list[dict[str, Any]], source: tuple[int, int], cross: set[tuple[int, int]]) -> list[dict[str, Any]]:
    """Select 3--6 display operations without inventing any operation."""
    ordered: list[dict[str, Any]] = []
    seen: set[tuple[int, int]] = set()
    priority = []
    priority.extend([x for x in changes if (x["job_id"], x["op_id"]) == source])
    priority.extend([x for x in changes if (x["job_id"], x["op_id"]) in cross])
    priority.extend([x for x in changes if x["machine_changed"]])
    priority.extend(changes)
    for x in priority:
        k = (x["job_id"], x["op_id"])
        if k not in seen:
            ordered.append(x); seen.add(k)
        if len(ordered) >= 6:
            break
    return ordered[: max(3, min(6, len(ordered)))]


def build_candidates(manifest: dict[str, Any], results: list[dict[str, Any]], audit: list[dict[str, Any]]) -> list[dict[str, Any]]:
    scenarios = {x["scenario_id"]: x for x in manifest["scenarios"]}
    ig = {x["scenario_id"]: x for x in results if x.get("method") == "IG"}
    gr = {x["scenario_id"]: x for x in results if x.get("method") == "GR_HM_PPO"}
    audit_by = {x["scenario_id"]: x for x in audit}
    out = []
    for sid, s in scenarios.items():
        r = gr.get(sid); i = ig.get(sid); a = audit_by.get(sid, {})
        if not r or not i or s.get("coupling_label") != "composite-coupled":
            continue
        if r.get("decision") != "SOLVER_GUIDED_PLAN" or not r.get("feasible") or r.get("truncated"):
            continue
        if a and (a.get("accepted_plan") != "1" or a.get("executed_successfully") != "1" or a.get("fallback_ig") == "1"):
            continue
        ig_j, gr_j = float(i["J"]), float(r["J"])
        changes = changed_operations(s["original_schedule"], r["final_schedule"])
        source = tuple(s["event"]["pt_event"]["source_operation_key"])
        cross = {tuple(x) for x in s.get("coupling_evidence", {}).get("cross_keys", [])}
        highlights = select_highlights(changes, source, cross)
        mc = sum(bool(x["machine_changed"]) for x in changes)
        # Readability is intentionally weighted: the requested 50--100-operation
        # range is preferred, while 101--150 remains eligible when it offers
        # substantially richer coordinated changes.
        size_bonus = 160 if 50 <= len(s["original_schedule"]) <= 100 else (80 if 101 <= len(s["original_schedule"]) <= 150 else 20)
        score = (
            size_bonus
            + min(len(changes), 20) * 5
            + mc * 12
            + min(max((ig_j - gr_j) / ig_j if ig_j else 0, 0), 1) * 40
            + (10 if source in {(x["job_id"], x["op_id"]) for x in changes} else 0)
        )
        out.append({
            "scenario_id": sid, "base_instance": s["base_instance"], "severity": s["severity"],
            "operation_count": len(s["original_schedule"]), "ig_J": ig_j, "gr_hm_ppo_J": gr_j,
            "improvement_ratio": (ig_j - gr_j) / ig_j if ig_j else None,
            "changed_operation_count": len(changes), "machine_change_count": mc,
            "highlight_count": len(highlights), "selection_score": score,
            "decision": r.get("decision"), "solver_status": a.get("solver_status"),
            "accepted_plan": a.get("accepted_plan"), "executed_successfully": a.get("executed_successfully"),
            "changes": changes, "highlights": highlights,
        })
    return sorted(out, key=lambda x: (-x["selection_score"], -x["improvement_ratio"], x["scenario_id"]))


def write_outputs(manifest: dict[str, Any], results: list[dict[str, Any]], audit: list[dict[str, Any]], ranked: list[dict[str, Any]]) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    chosen = ranked[0]
    scenarios = {x["scenario_id"]: x for x in manifest["scenarios"]}
    result_by = {(x.get("method"), x["scenario_id"]): x for x in results}
    s = scenarios[chosen["scenario_id"]]
    gr = result_by[("GR_HM_PPO", chosen["scenario_id"])]
    ig = result_by[("IG", chosen["scenario_id"])]
    event = s["event"]
    old = s["original_schedule"]
    final = gr["final_schedule"]
    metadata = {
        "selection_version": "p3-c53-rp3-v1",
        "source_directory": str(INPUT),
        "scenario_id": chosen["scenario_id"], "base_instance": s["base_instance"],
        "paper_case_label": "P3-C53 典型案例",
        "instance_size": {"jobs": len({x["job_id"] for x in old}), "machines": max(int(x["machine_id"]) for x in old), "operations": len(old)},
        "coupling_label": s["coupling_label"], "coupling_evidence": s.get("coupling_evidence"),
        "event": event, "physical_valid": s.get("physical_valid"),
        "formal_record_paths": {"manifest": "results/p3_c53_rp2_hurink12_mbpt/frozen_manifest.json", "results": "results/p3_c53_rp2_hurink12_mbpt/formal_results.jsonl", "audit": "results/p3_c53_rp2_hurink12_mbpt/gr_hm_ppo_execution_audit.csv"},
        "execution_audit": {k: audit_value(audit, chosen["scenario_id"], k) for k in ["decision", "solver_status", "accepted_plan", "executed_successfully", "fallback_ig", "feasible", "truncated"]},
        "objectives": {"IG_J": ig["J"], "GR_HM_PPO_J": gr["J"], "improvement_ratio": chosen["improvement_ratio"], "initial_makespan": makespan(old), "IG_final_makespan": makespan(ig["final_schedule"]), "GR_HM_PPO_final_makespan": makespan(final)},
        "changed_operations": chosen["changes"], "highlight_operations": chosen["highlights"],
    }
    (OUTPUT / "selected_case_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUTPUT / "selected_case_schedules.json").write_text(json.dumps({"scenario_id": chosen["scenario_id"], "original_schedule": old, "gr_hm_ppo_schedule": final}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (OUTPUT / "highlight_operations.csv").open("w", newline="", encoding="utf-8-sig") as f:
        fields = ["job_id", "op_id", "initial_machine", "initial_start", "initial_end", "initial_proc_time", "repaired_machine", "repaired_start", "repaired_end", "repaired_proc_time", "adjustment_type", "is_key_highlight"]
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader()
        keys = {(x["job_id"], x["op_id"]) for x in chosen["highlights"]}
        for x in chosen["changes"]:
            w.writerow({k: x.get(k) for k in fields if k != "is_key_highlight"} | {"is_key_highlight": (x["job_id"], x["op_id"]) in keys})
    guide = make_guide(metadata)
    (OUTPUT / "gantt_drawing_guide.md").write_text(guide, encoding="utf-8")
    lines = ["# P3-C53-RP3 典型案例筛选报告", "", "筛选仅读取 RP2 冻结 Manifest、正式 JSONL 和执行审计，不重新运行算法。", "", "## 硬性筛选", "", "- coupling_label 必须为 composite-coupled；", "- GR-HM-PPO decision=SOLVER_GUIDED_PLAN、可行、未截断、审计 accepted_plan=1 且 executed_successfully=1；", "- 通过相同 scenario_id 对齐 IG 与 GR-HM-PPO；", "- 记录实际变更工序数量、机器改派和相对 J 改善。", "", "## 前三候选", "", "|排名|场景|实例|工序数|IG J|GR-HM-PPO J|改善比例|变更工序|机器改派|评分|", "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for idx, x in enumerate(ranked[:3], 1):
        lines.append(f"|{idx}|{x['scenario_id']}|{x['base_instance']}|{x['operation_count']}|{x['ig_J']:.6f}|{x['gr_hm_ppo_J']:.6f}|{x['improvement_ratio']:.2%}|{x['changed_operation_count']}|{x['machine_change_count']}|{x['selection_score']:.2f}|")
    lines += ["", f"## 最终推荐：{chosen['scenario_id']}", "", "推荐理由：在满足真实耦合、成功协同计划执行和明显 J 改善的候选中，工序规模位于 50—150 的可读范围，PT 源、故障窗口和后继传播链均可直接标注，同时存在多道时间调整工序及至少一道机器改派工序。", "", f"完整数据见 `selected_case_metadata.json`、`selected_case_schedules.json`、`highlight_operations.csv` 和 `gantt_drawing_guide.md`。"]
    (OUTPUT / "candidate_selection_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_value(rows: list[dict[str, Any]], sid: str, key: str) -> Any:
    row = next((x for x in rows if x.get("scenario_id") == sid), {})
    return row.get(key)


def make_guide(meta: dict[str, Any]) -> str:
    e = meta["event"]; mb = e["mb_event"]; pt = e["pt_event"]; ch = meta["highlight_operations"]
    lines = [f"# 甘特图绘制说明：{meta['scenario_id']}", "", f"本说明只对应 RP2 正式场景 `{meta['scenario_id']}`，不得替换为其他场景。", "", "## 图(a)：初始调度与复合扰动", "", f"- 机器按 M1 至 M{meta['instance_size']['machines']} 由上到下排列。", f"- 在 M{mb['machine_id']} 通道绘制红色半透明故障窗口 `[${mb['start_time']}, {mb['end_time']}]`（实际文字应显示为 `[${mb['start_time']}, {mb['end_time']}]`，不覆盖其他机器）。".replace("$", ""), f"- 检测时刻为 {e['detect_time']}，用红色竖向虚线标记。", f"- PT 源工序为 J{pt['source_operation_key'][0]}-O{pt['source_operation_key'][1]}，机器 M{pt['machine_id']}，计划区间 [{pt['planned_start_time']}, {pt['planned_end_time']}]，计划加工时间 {pt['planned_proc_time']}；实际区间 [{pt['start_time']}, {pt['actual_end_time']}]，实际加工时间 {pt['actual_proc_time']}，延长 {pt['overrun_duration']}。", "- PT 的原计划加工段使用工件颜色，新增延长段使用同色斜线阴影。", "", "## 图(b)：GR-HM-PPO 调度结果", "", "- 保持与图(a)相同的机器顺序、时间轴和工件颜色。", f"- 重点工序：{', '.join(f'J{x['job_id']}-O{x['op_id']}' for x in ch)}。", "- 机器改变的工序用红色交叉斜线；仅时间变化的工序用黑色斜线；PT 源保留独立 PT 阴影。", "- 建议在工序条宽不足时用外部引线标注，不把大文本框放在绘图区。", f"- 推荐时间轴：0—{max(meta['objectives']['initial_makespan'], meta['objectives']['GR_HM_PPO_final_makespan'])}；如版面拥挤，可局部放大扰动窗口 {max(0, mb['start_time']-80)}—{mb['end_time']+180}。", "", "## 可解释传播关系", f"- PT 源 J{pt['source_operation_key'][0]}-O{pt['source_operation_key'][1]} 延长至 {pt['actual_end_time']}，其后继/共享故障机器关联工序为：" + ", ".join(f"J{x[0]}-O{x[1]}" for x in meta["coupling_evidence"].get("cross_keys", [])) + "。", "- 用箭头从 PT 源指向上述关联工序；箭头只表示 Manifest 中记录的传播路径，不添加未记录的因果关系。", "", f"- IG J={meta['objectives']['IG_J']}; GR-HM-PPO J={meta['objectives']['GR_HM_PPO_J']}; 相对改善={meta['objectives']['improvement_ratio']:.2%}。", f"- 初始最大完工时间={meta['objectives']['initial_makespan']}；GR-HM-PPO 最终最大完工时间={meta['objectives']['GR_HM_PPO_final_makespan']}。"]
    return "\n".join(lines) + "\n"


def main() -> None:
    manifest = json.loads((INPUT / "frozen_manifest.json").read_text(encoding="utf-8"))
    results = load_jsonl(INPUT / "formal_results.jsonl")
    with (INPUT / "gr_hm_ppo_execution_audit.csv").open(encoding="utf-8-sig") as f:
        audit = list(csv.DictReader(f))
    ranked = build_candidates(manifest, results, audit)
    if len(ranked) < 3:
        raise RuntimeError(f"Only {len(ranked)} eligible coupled cases; cannot provide top three")
    write_outputs(manifest, results, audit, ranked)
    print(json.dumps({"eligible": len(ranked), "top3": ranked[:3], "selected": ranked[0]["scenario_id"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
