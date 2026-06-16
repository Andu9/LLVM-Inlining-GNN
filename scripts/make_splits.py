import json
import random
import argparse
from pathlib import Path

def parseArgs() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = 'Create train/val/test splits by graph')
    p.add_argument('--graph-dir', required = True)
    p.add_argument('--train', type = float, default = 0.8)
    p.add_argument('--val', type = float, default = 0.1)
    p.add_argument('--seed', type = int, default = 42)
    return p.parse_args()

def main() -> None:
    args = parseArgs()
    graphDir = Path(args.graph_dir)
    files = sorted(p.name for p in graphDir.glob('*_callgraph.json'))
    shuffler = random.Random(args.seed)
    shuffler.shuffle(files)

    n = len(files)
    n_train = int(n * args.train)
    n_val = int(n * args.val)
    train = files[:n_train]
    val = files[n_train:n_train + n_val]
    test = files[n_train + n_val:]

    splits = {'train': train, 'val': val, 'test': test}
    out = graphDir / 'splits.json'
    out.write_text(json.dumps(splits, indent=2))
    print(f'Wrote {out}')
    print(f'train={len(train)} val={len(val)} test={len(test)}')

if __name__ == '__main__':
    main()
