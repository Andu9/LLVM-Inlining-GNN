from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import re
import subprocess
from collections import Counter
from pathlib import Path

from compile_db import loadCompileDB, graphIDForCommand, normalizeBaseCompileArgs

INLINE_RE = re.compile(r"'(?P<callee>[^']+)'\s+inlined into\s+'(?P<caller>[^']+)'")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--compile-db', required = True)
    p.add_argument('--graph-dir', required = True)
    p.add_argument('--out-dir', required = True)
    p.add_argument('--clang', default = 'clang')
    p.add_argument('--jobs', type = int, default = max(1, mp.cpu_count() // 2))
    p.add_argument('--limit', type = int)
    return p.parse_args()

def parse_inline_pairs(stderr: str) -> Counter[tuple[str, str]]:
    counts: Counter[tuple[str, str]] = Counter()
    for line in stderr.splitlines():
        m = INLINE_RE.search(line)
        if m:
            counts[(m.group('caller'), m.group('callee'))] += 1
    return counts


def label_one(item: tuple[dict, str, str]) -> tuple[str, bool, str]:
    record, graph_dir, out_dir = item
    from compile_db import CompileCommand

    cmd = CompileCommand(
        directory = Path(record['directory']),
        file = Path(record['file']),
        arguments = record['arguments'],
        output = record.get('output'),
    )
    graph_id = record['graph_id']
    graph_path = Path(graph_dir) / f'{graph_id}_callgraph.json'
    if not graph_path.exists():
        return graph_id, False, f'missing graph file {graph_path}'

    graph = json.loads(graph_path.read_text())
    compile_args = normalizeBaseCompileArgs(cmd, clangBin = record['clang'])
    label_cmd = compile_args + [
        '-O2',
        '-Rpass=inline',
        '-c',
        str(cmd.absFile),
        '-o',
        str((Path(out_dir).resolve() / f'{graph_id}.o')),
    ]
    try:
        proc = subprocess.run(
            label_cmd,
            cwd = cmd.directory,
            capture_output = True,
            text = True,
            check = True,
        )
    except subprocess.CalledProcessError as e:
        return graph_id, False, f'label compile failed: {e.stderr[:4000]}'

    inline_pairs = parse_inline_pairs(proc.stderr)
    remaining = inline_pairs.copy()
    labelled = 0
    for edge in graph.get('edges', []):
        key = (edge.get('caller', ''), edge.get('callee', ''))
        if remaining[key] > 0:
            edge['was_inlined'] = 1
            remaining[key] -= 1
        else:
            edge['was_inlined'] = 0
        labelled += 1

    out_path = Path(out_dir).resolve() / graph_path.name
    out_path.parent.mkdir(parents = True, exist_ok = True)
    out_path.write_text(json.dumps(graph, indent = 2))
    return graph_id, True, f'labelled {labelled} edges'


def main() -> None:
    args = parse_args()
    graph_dir = Path(args.graph_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    compile_db_path = Path(args.compile_db).resolve()
    build_root = compile_db_path.parent
    commands = loadCompileDB(compile_db_path)

    commands = [
        cmd for cmd in commands
        if (graph_dir / f'{graphIDForCommand(cmd, rootHint = build_root.parent)}_callgraph.json').exists()
    ]

    if args.limit:
        commands = commands[:args.limit]

    items = []
    for cmd in commands:
        items.append(({
            'directory': str(cmd.directory),
            'file': str(cmd.file),
            'arguments': list(cmd.arguments),
            'output': cmd.output,
            'graph_id': graphIDForCommand(cmd, rootHint=build_root.parent),
            'clang': args.clang,
        }, str(graph_dir), str(out_dir)))

    with mp.Pool(processes=args.jobs) as pool:
        results = pool.map(label_one, items)

    ok = sum(1 for _, success, _ in results if success)
    fail = len(results) - ok
    print(f'Labelled graphs: {ok} succeeded, {fail} failed')
    failures = [{'graph_id': gid, 'error': msg} for gid, success, msg in results if not success]
    failures_path = out_dir / 'label_failures.json'
    failures_path.write_text(json.dumps(failures, indent = 2))
    print(f'Failure log: {failures_path}')


if __name__ == '__main__':
    main()
