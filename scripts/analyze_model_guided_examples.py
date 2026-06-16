import json
from pathlib import Path

path = Path('runs/mlp_quality_vs_o2_t08_examples/model_guided_results.jsonl')

rows = []
with path.open(encoding = 'utf-8') as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

ok = [r for r in rows if r.get('ok')]

eps = 1e-12

# Comparație model vs Clang -O2
wins_clang = [r for r in ok if r['model_size_delta_pct_vs_clang_o2'] < -eps]
same_clang = [r for r in ok if abs(r['model_size_delta_pct_vs_clang_o2']) <= eps]
losses_clang = [r for r in ok if r['model_size_delta_pct_vs_clang_o2'] > eps]

# Comparație model vs noinline IR
wins_noinline = [r for r in ok if r['model_size_delta_pct_vs_noinline_ir'] < -eps]
same_noinline = [r for r in ok if abs(r['model_size_delta_pct_vs_noinline_ir']) <= eps]
losses_noinline = [r for r in ok if r['model_size_delta_pct_vs_noinline_ir'] > eps]

print('TOTAL OK:', len(ok))

print('\nMODEL vs CLANG -O2')
print('castiga:', len(wins_clang))
print('neschimbat:', len(same_clang))
print('pierde:', len(losses_clang))

print('\nMODEL vs NOINLINE IR')
print('castiga:', len(wins_noinline))
print('neschimbat:', len(same_noinline))
print('pierde:', len(losses_noinline))

def short_name(r):
    return Path(r['source_file']).as_posix()

print('\nCELE MAI BUNE CAZURI vs CLANG -O2:')
for r in sorted(wins_clang, key = lambda x: x['model_size_delta_pct_vs_clang_o2'])[:5]:
    print(
        short_name(r),
        'delta=', round(r['model_size_delta_pct_vs_clang_o2'], 3),
        'clang=', r['clang_o2_size_bytes'],
        'model=', r['model_size_bytes'],
        'inline=', r['predicted_inline_functions'],
    )

print('\nCELE MAI PROASTE CAZURI vs CLANG -O2:')
for r in sorted(losses_clang, key = lambda x: x['model_size_delta_pct_vs_clang_o2'], reverse = True)[:5]:
    print(
        short_name(r),
        'delta=', round(r['model_size_delta_pct_vs_clang_o2'], 3),
        'clang=', r['clang_o2_size_bytes'],
        'model=', r['model_size_bytes'],
        'inline=', r['predicted_inline_functions'],
    )

print('\nCELE MAI BUNE CAZURI vs NOINLINE IR:')
for r in sorted(wins_noinline, key = lambda x: x['model_size_delta_pct_vs_noinline_ir'])[:5]:
    print(
        short_name(r),
        'delta=', round(r['model_size_delta_pct_vs_noinline_ir'], 3),
        'noinline=', r['noinline_ir_size_bytes'],
        'model=', r['model_size_bytes'],
        'inline=', r['predicted_inline_functions'],
    )