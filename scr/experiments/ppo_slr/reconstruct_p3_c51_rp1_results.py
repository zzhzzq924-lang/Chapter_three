from pathlib import Path
import sys
def main(directory='.'):
    d=Path(directory); parts=sorted(d.glob('ablation_results_900_rp1.part*.jsonl'))
    if len(parts)!=45: raise SystemExit(f'expected 45 parts, got {len(parts)}')
    out=d/'ablation_results_900_rp1_reconstructed.jsonl'
    with out.open('w',encoding='utf8',newline='') as w:
        for p in parts: w.write(p.read_text(encoding='utf8'))
    print(out, sum(1 for _ in out.open(encoding='utf8')))
if __name__=='__main__': main(sys.argv[1] if len(sys.argv)>1 else '.')

