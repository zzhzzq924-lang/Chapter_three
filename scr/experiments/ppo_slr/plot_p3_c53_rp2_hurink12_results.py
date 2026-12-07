"""Plot the C53-RP2 frozen-result figures without touching C53 outputs."""
from __future__ import annotations
import shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results" / "p3_c53_rp2_hurink12_mbpt"
sys.path[:0] = [str(ROOT / "scr"), str(Path(__file__).resolve().parent)]
import plot_p3_c53_hurink12_results as base


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    alias = OUT / "hurink12_manifest.json"
    shutil.copyfile(OUT / "frozen_manifest.json", alias)
    base.OUT = OUT
    try:
        base.main()
    finally:
        if alias.exists():
            alias.unlink()


if __name__ == "__main__":
    main()
