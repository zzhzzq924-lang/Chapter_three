"""C53-RP2 runner using the frozen RP2 manifest and C53 real interfaces."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = ROOT / "scr" / "experiments" / "ppo_slr"
sys.path[:0] = [str(ROOT / "scr"), str(HERE)]
import run_p3_c53_hurink12_mbpt as base

base.OUT = ROOT / "results" / "p3_c53_rp2_hurink12_mbpt"
base.MAN = base.OUT / "frozen_manifest.json"
base.OUT.mkdir(parents=True, exist_ok=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--pilot", action="store_true")
    ap.add_argument("--formal", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    if args.prepare:
        print(json.dumps({"manifest": str(base.MAN), "sha256": hashlib.sha256(base.MAN.read_bytes()).hexdigest(), "scenarios": len(base.load_rows())}, ensure_ascii=False))
    if args.validate:
        print(json.dumps(base.validate_manifest(), ensure_ascii=False))
    if args.pilot:
        print(json.dumps(base.run_pilot(), ensure_ascii=False, default=str))
    if args.formal:
        print(json.dumps(base.run_formal(args.resume), ensure_ascii=False))
    if args.report:
        print(json.dumps(base.aggregate(), ensure_ascii=False))
        from report_p3_c53_rp2_hurink12_mbpt import build_report
        print(json.dumps(build_report(), ensure_ascii=False))


if __name__ == "__main__":
    main()
