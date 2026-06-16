import json
import csv
from pathlib import Path

ROOT = Path('thesis_results')
rows = []

for summary_path in ROOT.rglob('summary.json'):
    try:
        data = json.loads(summary_path.read_text(encoding = 'utf-8'))
    except Exception as e:
        print(f'Could not read {summary_path}: {e}')
        continue

    row = {'experiment_folder': str(summary_path.parent)}
    for key, value in data.items():
        if isinstance(value, (int, float, str, bool)) or value is None:
            row[key] = value

    rows.append(row)

out_path = ROOT / 'all_benchmark_summaries.csv'

if rows:
    keys = sorted({k for row in rows for k in row.keys()})
    with out_path.open('w', newline = '', encoding = 'utf-8') as f:
        writer = csv.DictWriter(f, fieldnames = keys)
        writer.writeheader()
        writer.writerows(rows)
    print(f'Saved {out_path}')
else:
    print('No summary.json files found.')