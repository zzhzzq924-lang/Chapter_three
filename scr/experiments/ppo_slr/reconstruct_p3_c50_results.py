from pathlib import Path
OUT=Path(__file__).resolve().parents[3]/'results'/'p3_c50_formal_comparison_150'
parts=sorted(OUT.glob('formal_results_600_final.part*.jsonl'))
(OUT/'formal_results_600.reconstructed.jsonl').write_text(''.join(p.read_text(encoding='utf-8') for p in parts),encoding='utf-8')
print(len(parts), 'chunks reconstructed')

