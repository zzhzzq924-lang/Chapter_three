import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_p3_c18_validation_and_oof_bundle():
    validation = json.loads((ROOT / "results" / "p3_c18" / "sampling_validation.json").read_text(encoding="utf-8"))
    assert validation["raw_records"] == 1665
    assert validation["excluded_records"] == 160
    assert validation["usable_records"] == 1505
    metrics = json.loads((ROOT / "results" / "p3_c18" / "grouped_oof_metrics.json").read_text(encoding="utf-8"))
    summary = metrics["summary"]
    assert summary["duplicates"] == 0
    assert summary["labels"]["equal"] > 0
    assert summary["selected_rule"]["harmful_rate"] == 0.0
