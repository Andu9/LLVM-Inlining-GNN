import argparse
import json
import os
import re
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from tqdm import tqdm

from compile_db import CompileCommand, graphIDForCommand, loadCompileDB, normalizeBaseCompileArgs

@dataclass
class BuildResult:
    ok: bool
    artifact: Path | None
    size_bytes: int | None
    compileSeconds: float | None
    error: str | None = None

@dataclass
class RunResult:
    ok: bool
    medianSeconds: float | None
    samples: list[float]
    error: str | None = None

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description = (
            'Create callee-level size/performance inlining quality labels. '
        )
    )
    p.add_argument('--compile-db', required = True)
    p.add_argument('--graph-dir', required = True, help = 'Existing *_callgraph.json files to relabel')
    p.add_argument('--out-dir', required=True, help = 'Where relabelled graphs and measurements are written')
    p.add_argument('--clang', default = 'clang')
    p.add_argument('--opt', default = 'opt')
    p.add_argument('--mode', choices = ['object', 'executable'], default = 'object')
    p.add_argument('--run', action = 'store_true', help = 'Run executable variants and use runtime in the benefit score')
    p.add_argument('--run-args', default = '', help = 'Arguments appended when running executables')
    p.add_argument('--repeats', type = int, default = 7)
    p.add_argument('--warmups', type = int, default = 1)
    p.add_argument('--limit-graphs', type = int)
    p.add_argument('--limit-edges-per-graph', type = int, default = 20)
    p.add_argument('--min-benefit', type = float, default=0.0, help = 'Benefit threshold for was_inlined = 1')
    p.add_argument('--size-lambda', type = float, default = 0.10, help = 'Penalty multiplier for size growth percent')
    p.add_argument('--timeout', type = float, default = 20.0)
    p.add_argument('--ir-opt-level', default = '-O2', help = 'Optimization level used when producing no-inline LLVM IR')
    p.add_argument('--legacy-unoptimized-ir', action = 'store_true', help = 'Old -O0 -disable-llvm-passes IR pipeline; only for reproducing old runs')
    p.add_argument('--keep-temp', action = 'store_true')
    return p.parse_args()

def run_cmd(cmd: list[str], cwd: Path | None = None, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout)

def compile_to_ir(
    cmd: CompileCommand,
    clang_bin: str,
    ll_path: Path,
    ir_opt_level: str = '-O2',
    legacy_unoptimized_ir: bool = False,
) -> tuple[bool, str]:
    base = normalizeBaseCompileArgs(cmd, clangBin = clang_bin)
    if legacy_unoptimized_ir:
        policy_flags = ['-O0', '-fno-inline', '-Xclang', '-disable-llvm-passes']
    else:
        policy_flags = [ir_opt_level, '-fno-inline', '-fno-inline-functions']
    compile_cmd = base + policy_flags + ['-S', '-emit-llvm', str(cmd.absFile), '-o', str(ll_path)]
    try:
        proc = run_cmd(compile_cmd, cwd = cmd.directory)
    except Exception as e:
        return False, str(e)
    if proc.returncode != 0:
        return False, proc.stderr[-4000:]
    return True, ''

def quote_ir_name(name: str) -> str:
    if name.startswith('"') and name.endswith('"'):
        return name
    if re.fullmatch(r'[-a-zA-Z$._0-9]+', name):
        return name
    escaped = name.replace('\\', r'\\').replace('"', r'\"')
    return f'"{escaped}"'

def unquote_ir_name(name: str) -> str:
    if name.startswith('"') and name.endswith('"'):
        return name[1:-1].replace(r'\"', '"').replace(r'\\', '\\')
    return name

def find_defined_function_names(ir_text: str) -> set[str]:
    names: set[str] = set()
    for m in re.finditer(r'(?m)^define\b[^@]*@([^\s(]+)\(', ir_text):
        names.add(unquote_ir_name(m.group(1)))
    return names

def strip_function_attrs(line: str, attrs: Iterable[str]) -> str:
    for attr in attrs:
        line = re.sub(rf'\b{re.escape(attr)}\b', '', line)
    return re.sub(r'\s+', ' ', line).rstrip()

def strip_attr_from_referenced_group(ir_text: str, function_line: str, attrs: Iterable[str]) -> str:
    m = re.search(r'\s#(\d+)', function_line)
    if not m:
        return ir_text
    group_id = m.group(1)

    def repl(match: re.Match) -> str:
        line = match.group(0)
        for attr in attrs:
            line = re.sub(rf'\b{re.escape(attr)}\b', '', line)
        return re.sub(r'\s+', ' ', line).replace('{ ', '{').replace(' }', '}')

    pattern = re.compile(rf'(?m)^attributes #{group_id} = \{{[^\n]*\}}$')
    return pattern.sub(repl, ir_text)

def add_attr_to_function_def(ir_text: str, function_name: str, attr: str) -> tuple[str, bool]:
    target = quote_ir_name(function_name)
    pattern = re.compile(rf'(?m)^(define\b[^@]*@{re.escape(target)}\([^\n]*?\))([^\n]*)$')
    m = pattern.search(ir_text)
    if not m:
        return ir_text, False

    original_line = m.group(0)
    if attr == 'alwaysinline':
        bad_attrs = {'noinline', 'optnone', 'alwaysinline'}
    elif attr == 'noinline':
        bad_attrs = {'alwaysinline', 'optnone', 'noinline'}
    else:
        bad_attrs = {attr}

    line2 = strip_function_attrs(original_line, bad_attrs)
    ir_text = strip_attr_from_referenced_group(ir_text, original_line, bad_attrs)

    hash_match = re.search(r'\s#\d+', line2)
    if hash_match:
        idx = hash_match.start()
        line2 = line2[:idx] + f' {attr}' + line2[idx:]
    else:
        line2 = line2 + f' {attr}'
    line2 = re.sub(r'\s+', ' ', line2).rstrip()
    return ir_text[: m.start()] + line2 + ir_text[m.end() :], True

def build_variant(clang_bin: str, ir_path: Path, artifact_path: Path, mode: str, timeout: float) -> BuildResult:
    cmd = [clang_bin, '-O2', str(ir_path), '-o', str(artifact_path)]
    if mode == 'object':
        cmd.insert(2, '-c')
    start = time.perf_counter()
    try:
        proc = run_cmd(cmd, timeout = timeout)
    except Exception as e:
        return BuildResult(False, None, None, None, str(e))
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        return BuildResult(False, None, None, elapsed, proc.stderr[-4000:])
    try:
        size = artifact_path.stat().st_size
    except FileNotFoundError:
        return BuildResult(False, None, None, elapsed, 'artifact was not produced')
    return BuildResult(True, artifact_path, size, elapsed, None)

def run_executable(exe: Path, run_args: str, repeats: int, warmups: int, timeout: float) -> RunResult:
    args = [str(exe)]
    if run_args.strip():
        import shlex
        args += shlex.split(run_args, posix=os.name != 'nt')
    samples: list[float] = []
    try:
        for _ in range(warmups):
            proc = run_cmd(args, timeout=timeout)
            if proc.returncode != 0:
                return RunResult(False, None, samples, proc.stderr[-2000:])
        for _ in range(repeats):
            start = time.perf_counter()
            proc = run_cmd(args, timeout = timeout)
            elapsed = time.perf_counter() - start
            if proc.returncode != 0:
                return RunResult(False, None, samples, proc.stderr[-2000:])
            samples.append(elapsed)
    except Exception as e:
        return RunResult(False, None, samples, str(e))
    return RunResult(True, statistics.median(samples), samples, None)


def benefit_score(
    baseline_size: int,
    inline_size: int,
    noinline_size: int,
    baseline_time: float | None,
    inline_time: float | None,
    noinline_time: float | None,
    size_lambda: float,
) -> dict[str, float | None]:
    size_growth_pct = 100.0 * (inline_size - noinline_size) / max(noinline_size, 1)
    size_delta_vs_baseline_pct = 100.0 * (inline_size - baseline_size) / max(baseline_size, 1)
    runtime_improvement_pct = None
    if inline_time is not None and noinline_time is not None:
        runtime_improvement_pct = 100.0 * (noinline_time - inline_time) / max(noinline_time, 1e-12)
        benefit = runtime_improvement_pct - size_lambda * max(size_growth_pct, 0.0)
    else:
        benefit = -size_growth_pct
    return {
        'benefit_score': benefit,
        'runtime_improvement_pct': runtime_improvement_pct,
        'size_growth_pct': size_growth_pct,
        'size_delta_vs_baseline_pct': size_delta_vs_baseline_pct,
    }


def main() -> None:
    args = parse_args()
    compile_db_path = Path(args.compile_db).resolve()
    graph_dir = Path(args.graph_dir).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok = True)
    measurements_path = out_dir / 'quality_measurements.jsonl'
    failures_path = out_dir / 'quality_failures.jsonl'
    measurements_path.write_text('', encoding = 'utf-8')
    failures_path.write_text('', encoding = 'utf-8')

    build_root = compile_db_path.parent
    commands = loadCompileDB(compile_db_path)
    items: list[tuple[CompileCommand, Path, str]] = []
    for cmd in commands:
        gid = graphIDForCommand(cmd, rootHint = build_root.parent)
        gp = graph_dir / f'{gid}_callgraph.json'
        if gp.exists():
            items.append((cmd, gp, gid))
    if args.limit_graphs:
        items = items[: args.limit_graphs]

    ok_graphs = 0
    measured_callees = 0
    measured_edges = 0
    failed_callees = 0

    progress = tqdm(items, total=len(items), desc = 'Labelling', unit = 'graph', dynamic_ncols = True)
    for cmd, graph_path, gid in progress:
        graph = json.loads(graph_path.read_text(encoding = 'utf-8'))
        all_edges = graph.get('edges', [])
        candidate_edges = all_edges[: args.limit_edges_per_graph] if args.limit_edges_per_graph else all_edges
        if not candidate_edges:
            continue

        tmp_ctx = tempfile.TemporaryDirectory(prefix = 'inline-quality-')
        tmp = Path(tmp_ctx.name)
        try:
            base_ll = tmp / f'{gid}.ll'
            ok, err = compile_to_ir(cmd, args.clang, base_ll, args.ir_opt_level, args.legacy_unoptimized_ir)
            if not ok:
                with failures_path.open('a', encoding = 'utf-8') as f:
                    f.write(json.dumps({'graph_id': gid, 'stage': 'compile_to_ir', 'error': err}) + '\n')
                continue

            ir = base_ll.read_text(encoding = 'utf-8', errors = 'replace')
            defined = find_defined_function_names(ir)

            baseline_artifact = tmp / ('baseline.exe' if args.mode == 'executable' else 'baseline.o')
            baseline = build_variant(args.clang, base_ll, baseline_artifact, args.mode, args.timeout)
            if not baseline.ok or baseline.size_bytes is None:
                with failures_path.open('a', encoding = 'utf-8') as f:
                    f.write(json.dumps({'graph_id': gid, 'stage': 'baseline_build', 'error': baseline.error}) + '\n')
                continue

            baseline_run = None
            if args.run and args.mode == 'executable':
                baseline_run = run_executable(baseline_artifact, args.run_args, args.repeats, args.warmups, args.timeout)
                if not baseline_run.ok:
                    with failures_path.open('a', encoding = 'utf-8') as f:
                        f.write(json.dumps({'graph_id': gid, 'stage': 'baseline_run', 'error': baseline_run.error}) + '\n')
                    continue

            unique_callees = sorted({str(e.get('callee', '')) for e in candidate_edges if str(e.get('callee', '')) in defined})
            callee_results: dict[str, dict] = {}

            for callee in unique_callees:
                inline_ir, changed_i = add_attr_to_function_def(ir, callee, 'alwaysinline')
                noinline_ir, changed_n = add_attr_to_function_def(ir, callee, 'noinline')
                if not changed_i or not changed_n:
                    continue

                inline_ll = tmp / f'callee_{len(callee_results)}_always.ll'
                noinline_ll = tmp / f'callee_{len(callee_results)}_noinline.ll'
                inline_ll.write_text(inline_ir, encoding = 'utf-8')
                noinline_ll.write_text(noinline_ir, encoding = 'utf-8')

                inline_artifact = tmp / (f'callee_{len(callee_results)}_always.exe' if args.mode == 'executable' else f'callee_{len(callee_results)}_always.o')
                noinline_artifact = tmp / (f'callee_{len(callee_results)}_noinline.exe' if args.mode == 'executable' else f'callee_{len(callee_results)}_noinline.o')
                inline_build = build_variant(args.clang, inline_ll, inline_artifact, args.mode, args.timeout)
                noinline_build = build_variant(args.clang, noinline_ll, noinline_artifact, args.mode, args.timeout)

                if not inline_build.ok or not noinline_build.ok or inline_build.size_bytes is None or noinline_build.size_bytes is None:
                    failed_callees += 1
                    with failures_path.open('a', encoding = 'utf-8') as f:
                        f.write(json.dumps({
                            'graph_id': gid,
                            'callee': callee,
                            'stage': 'variant_build',
                            'alwaysinline_error': inline_build.error,
                            'noinline_error': noinline_build.error,
                        }) + '\n')
                    continue

                inline_run = noinline_run = None
                if args.run and args.mode == 'executable':
                    inline_run = run_executable(inline_artifact, args.run_args, args.repeats, args.warmups, args.timeout)
                    noinline_run = run_executable(noinline_artifact, args.run_args, args.repeats, args.warmups, args.timeout)
                    if not inline_run.ok or not noinline_run.ok:
                        failed_callees += 1
                        with failures_path.open('a', encoding = 'utf-8') as f:
                            f.write(json.dumps({
                                'graph_id': gid,
                                'callee': callee,
                                'stage': 'variant_run',
                                'alwaysinline_error': inline_run.error if inline_run else None,
                                'noinline_error': noinline_run.error if noinline_run else None,
                            }) + '\n')
                        continue

                scores = benefit_score(
                    baseline.size_bytes,
                    inline_build.size_bytes,
                    noinline_build.size_bytes,
                    baseline_run.medianSeconds if baseline_run else None,
                    inline_run.medianSeconds if inline_run else None,
                    noinline_run.medianSeconds if noinline_run else None,
                    args.size_lambda,
                )
                label = 1 if float(scores['benefit_score'] or 0.0) > args.min_benefit else 0
                callee_results[callee] = {
                    'label': label,
                    'scores': scores,
                    'baseline_size_bytes': baseline.size_bytes,
                    'alwaysinline_size_bytes': inline_build.size_bytes,
                    'noinline_size_bytes': noinline_build.size_bytes,
                    'baseline_median_seconds': baseline_run.medianSeconds if baseline_run else None,
                    'alwaysinline_median_seconds': inline_run.medianSeconds if inline_run else None,
                    'alwaysinline_samples': inline_run.samples if inline_run else None,
                    'noinline_median_seconds': noinline_run.medianSeconds if noinline_run else None,
                    'noinline_samples': noinline_run.samples if noinline_run else None,
                }
                measured_callees += 1
                with measurements_path.open('a', encoding = 'utf-8') as f:
                    f.write(json.dumps({
                        'graph_id': gid,
                        'callee': callee,
                        'mode': args.mode,
                        **scores,
                        'label': label,
                    }) + '\n')

            labelled_edges = []
            for edge in candidate_edges:
                callee = str(edge.get('callee', ''))
                result = callee_results.get(callee)
                if result is None:
                    continue
                scores = result['scores']
                edge = dict(edge)
                edge['quality_was_beneficial'] = result['label']
                edge['quality_benefit_score'] = scores['benefit_score']
                edge['was_inlined'] = result['label']
                edge['quality_runtime_improvement_pct'] = scores['runtime_improvement_pct']
                edge['quality_size_growth_pct'] = scores['size_growth_pct']
                edge['quality_baseline_size_bytes'] = result['baseline_size_bytes']
                edge['quality_alwaysinline_size_bytes'] = result['alwaysinline_size_bytes']
                edge['quality_noinline_size_bytes'] = result['noinline_size_bytes']
                if result['baseline_median_seconds'] is not None:
                    edge['quality_baseline_median_seconds'] = result['baseline_median_seconds']
                if result['alwaysinline_median_seconds'] is not None:
                    edge['quality_alwaysinline_median_seconds'] = result['alwaysinline_median_seconds']
                    edge['quality_alwaysinline_samples'] = result['alwaysinline_samples']
                if result['noinline_median_seconds'] is not None:
                    edge['quality_noinline_median_seconds'] = result['noinline_median_seconds']
                    edge['quality_noinline_samples'] = result['noinline_samples']
                labelled_edges.append(edge)

            graph['edges'] = labelled_edges
            graph['label_kind'] = 'callee_quality_benefit'
            if graph['edges']:
                (out_dir / graph_path.name).write_text(json.dumps(graph, indent = 2), encoding = 'utf-8')
                ok_graphs += 1
                measured_edges += len(graph['edges'])
        finally:
            if args.keep_temp:
                print(f'kept temp: {tmp}')
            else:
                tmp_ctx.cleanup()

        progress.set_postfix(ok = ok_graphs, callees = measured_callees, edges = measured_edges, failed = failed_callees)

    print(f'Quality-labelled graphs: {ok_graphs}')
    print(f'Measured callees: {measured_callees}; labelled edges: {measured_edges}; failed callees: {failed_callees}')
    print(f'Measurements: {measurements_path}')
    print(f'Failures: {failures_path}')

if __name__ == '__main__':
    main()
