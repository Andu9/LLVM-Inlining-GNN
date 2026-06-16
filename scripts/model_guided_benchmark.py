from tqdm import tqdm
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / 'scripts') not in sys.path:
    sys.path.insert(0, str(ROOT / 'scripts'))

from compile_db import CompileCommand, graphIDForCommand, loadCompileDB, normalizeBaseCompileArgs
from inliner_gnn.dataset import applyNorm, loadGraph
from inliner_gnn.models import buildModel

@dataclass
class BuildResult:
    ok: bool
    artifact: Path | None
    size_bytes: int | None
    seconds: float | None
    error: str | None = None

@dataclass
class RunResult:
    ok: bool
    median_seconds: float | None
    samples: list[float]
    error: str | None = None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--compile-db', required = True)
    p.add_argument('--graph-dir', required = True)
    p.add_argument('--checkpoint', required = True)
    p.add_argument('--config')
    p.add_argument('--out-dir', default = 'runs/model_guided_benchmark')
    p.add_argument('--clang', default = 'clang')
    p.add_argument('--mode', choices = ['object', 'executable'], default = 'object')
    p.add_argument('--run', action = 'store_true')
    p.add_argument('--run-args', default = '')
    p.add_argument('--repeats', type = int, default = 7)
    p.add_argument('--warmups', type = int, default = 1)
    p.add_argument('--timeout', type = float, default = 20.0)
    p.add_argument('--threshold', type = float, default = 0.5)
    p.add_argument('--force-noinline-negatives', action = 'store_true')
    p.add_argument('--limit-graphs', type = int)
    p.add_argument('--opt-level', default = '-O2', choices = ['-O2', '-Os', '-Oz'])
    p.add_argument('--keep-temp', action = 'store_true')
    return p.parse_args()

def run_cmd(cmd: list[str], cwd: Path | None = None, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, cwd = cwd, capture_output = True, text = True, timeout = timeout)

def load_cfg(checkpoint: dict, config_path: str | None) -> dict:
    if config_path:
        with open(config_path, 'r', encoding = 'utf-8') as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = checkpoint.get('config', {})
    if not cfg:
        raise ValueError('No config found. Pass --config explicitly.')
    return cfg

def load_trained_model(checkpoint_path: Path, config_path: str | None):
    ckpt = torch.load(checkpoint_path, map_location = 'cpu')
    cfg = load_cfg(ckpt, config_path)
    model = buildModel(cfg)
    model.load_state_dict(ckpt['model_state'])
    model.eval()
    return model, cfg

def graph_edge_indices(graph: dict) -> list[int]:
    nodes = sorted(graph.get('nodes', []), key = lambda n: int(n['idx']))
    name_to_idx = {n['name']: i for i, n in enumerate(nodes)}
    valid: list[int] = []
    for i, e in enumerate(graph.get('edges', [])):
        if e.get('caller') in name_to_idx and e.get('callee') in name_to_idx:
            if e.get('was_inlined', 0) in (0, 1):
                valid.append(i)
    return valid

def predict_edge_probabilities(model, graph_path: Path, stats_path: Path | None) -> list[tuple[int, dict, float]]:
    graph = json.loads(graph_path.read_text(encoding = 'utf-8'))
    data = loadGraph(graph_path)
    if data is None:
        return []
    if stats_path and stats_path.exists():
        stats = torch.load(stats_path, map_location = 'cpu')
        data = applyNorm(data, stats)
    with torch.no_grad():
        logits = model(data)
        probs = torch.sigmoid(logits).cpu().tolist()
    valid = graph_edge_indices(graph)
    out: list[tuple[int, dict, float]] = []
    for edge_i, prob in zip(valid, probs):
        out.append((edge_i, graph['edges'][edge_i], float(prob)))
    return out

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


def compile_to_ir(cmd: CompileCommand, clang_bin: str, ll_path: Path, opt_level: str) -> tuple[bool, str]:
    base = normalizeBaseCompileArgs(cmd, clangBin=clang_bin)
    compile_cmd = base + [
        opt_level,
        '-fno-inline',
        '-fno-inline-functions',
        '-S',
        '-emit-llvm',
        str(cmd.absFile),
        '-o',
        str(ll_path),
    ]
    try:
        proc = run_cmd(compile_cmd, cwd=cmd.directory)
    except Exception as e:
        return False, str(e)
    if proc.returncode != 0:
        return False, proc.stderr[-4000:]
    return True, ''

def build_source_baseline(cmd: CompileCommand, clang_bin: str, artifact_path: Path, mode: str, timeout: float, opt_level: str) -> BuildResult:
    base = normalizeBaseCompileArgs(cmd, clangBin=clang_bin)
    build_cmd = base + [opt_level]
    if mode == 'object':
        build_cmd += ['-c']
    build_cmd += [str(cmd.absFile), '-o', str(artifact_path)]
    start = time.perf_counter()
    try:
        proc = run_cmd(build_cmd, cwd=cmd.directory, timeout=timeout)
    except Exception as e:
        return BuildResult(False, None, None, None, str(e))
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        return BuildResult(False, None, None, elapsed, proc.stderr[-4000:])
    if not artifact_path.exists():
        return BuildResult(False, None, None, elapsed, "artifact was not produced")
    return BuildResult(True, artifact_path, artifact_path.stat().st_size, elapsed)


def build_ir_variant(clang_bin: str, ir_path: Path, artifact_path: Path, mode: str, timeout: float, opt_level: str) -> BuildResult:
    build_cmd = [clang_bin, opt_level, str(ir_path), '-o', str(artifact_path)]
    if mode == 'object':
        build_cmd.insert(2, '-c')
    start = time.perf_counter()
    try:
        proc = run_cmd(build_cmd, timeout = timeout)
    except Exception as e:
        return BuildResult(False, None, None, None, str(e))
    elapsed = time.perf_counter() - start
    if proc.returncode != 0:
        return BuildResult(False, None, None, elapsed, proc.stderr[-4000:])
    if not artifact_path.exists():
        return BuildResult(False, None, None, elapsed, 'artifact was not produced')
    return BuildResult(True, artifact_path, artifact_path.stat().st_size, elapsed)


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
            proc = run_cmd(args, timeout=timeout)
            elapsed = time.perf_counter() - start
            if proc.returncode != 0:
                return RunResult(False, None, samples, proc.stderr[-2000:])
            samples.append(elapsed)
    except Exception as e:
        return RunResult(False, None, samples, str(e))
    return RunResult(True, statistics.median(samples), samples)


def summarize(results: list[dict]) -> dict:
    ok = [r for r in results if r.get('ok')]
    if not ok:
        return {'total': len(results), 'ok': 0}
    size_deltas = [r['model_size_delta_pct_vs_clang_o2'] for r in ok if r.get('model_size_delta_pct_vs_clang_o2') is not None]
    noinline_deltas = [
        r['model_size_delta_pct_vs_noinline_ir']
        for r in ok
        if r.get('model_size_delta_pct_vs_noinline_ir') is not None
    ]
    runtime_deltas = [r['model_runtime_delta_pct_vs_clang_o2'] for r in ok if r.get('model_runtime_delta_pct_vs_clang_o2') is not None]
    summary = {
        'total': len(results),
        'ok': len(ok),
        'failed': len(results) - len(ok),
        'mean_size_delta_pct_vs_clang_o2': statistics.mean(size_deltas) if size_deltas else None,
        'median_size_delta_pct_vs_clang_o2': statistics.median(size_deltas) if size_deltas else None,
        'mean_predicted_inline_functions': statistics.mean([r.get('predicted_inline_functions', 0) for r in ok]),
        'mean_predicted_noinline_functions': statistics.mean([r.get('predicted_noinline_functions', 0) for r in ok]),
        'mean_size_delta_pct_vs_noinline_ir': statistics.mean(noinline_deltas) if noinline_deltas else None,
        'median_size_delta_pct_vs_noinline_ir': statistics.median(noinline_deltas) if noinline_deltas else None,
    }
    if runtime_deltas:
        summary['mean_runtime_delta_pct_vs_clang_o2'] = statistics.mean(runtime_deltas)
        summary['median_runtime_delta_pct_vs_clang_o2'] = statistics.median(runtime_deltas)
    return summary

def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / 'model_guided_results.jsonl'
    summary_path = out_dir / 'summary.json'
    results_path.write_text('', encoding = 'utf-8')

    model, cfg = load_trained_model(Path(args.checkpoint), args.config)
    data_root = Path(cfg.get('data_dir', args.graph_dir)).resolve()
    stats_path = data_root / 'stats.pt'

    compile_db_path = Path(args.compile_db).resolve()
    build_root = compile_db_path.parent
    graph_dir = Path(args.graph_dir).resolve()
    commands = loadCompileDB(compile_db_path)

    pairs: list[tuple[CompileCommand, Path, str]] = []
    for cmd in commands:
        gid = graphIDForCommand(cmd, rootHint=build_root.parent)
        gp = graph_dir / f'{gid}_callgraph.json'
        if gp.exists():
            pairs.append((cmd, gp, gid))
    if args.limit_graphs:
        pairs = pairs[: args.limit_graphs]

    all_results: list[dict] = []

    def record_result(rec: dict) -> None:
        all_results.append(rec)
        with results_path.open('a', encoding = 'utf-8') as f:
            f.write(json.dumps(rec, ensure_ascii=False) + '\n')
    progress = tqdm(
        pairs,
        total = len(pairs),
        desc = 'Benchmarking',
        unit = 'graph',
        dynamic_ncols = True,
    )

    for cmd, graph_path, gid in progress:
        tmp_ctx = tempfile.TemporaryDirectory(prefix = 'model-guided-inline-')
        tmp = Path(tmp_ctx.name)
        try:
            rec: dict = {'graph_id': gid, 'source_file': str(cmd.absFile), 'ok': False}
            predictions = predict_edge_probabilities(model, graph_path, stats_path)
            if not predictions:
                rec['error'] = 'no model predictions for graph'
                record_result(rec)
                continue

            source_baseline_artifact = tmp / ('clang_o2.exe' if args.mode == 'executable' else 'clang_o2.o')
            source_baseline = build_source_baseline(cmd, args.clang, source_baseline_artifact, args.mode, args.timeout, args.opt_level)
            if not source_baseline.ok or source_baseline.size_bytes is None:
                rec['stage'] = 'clang_o2_build'
                rec['error'] = source_baseline.error
                record_result(rec)
                continue

            base_ll = tmp / f'{gid}.ll'
            ok, err = compile_to_ir(cmd, args.clang, base_ll, args.opt_level)
            if not ok:
                rec['stage'] = 'compile_to_ir'
                rec['error'] = err
                record_result(rec)
                continue
            ir_text = base_ll.read_text(encoding = 'utf-8', errors = 'replace')
            defined = find_defined_function_names(ir_text)

            noinline_artifact = tmp / ('noinline_ir.exe' if args.mode == 'executable' else 'noinline_ir.o')
            noinline_build = build_ir_variant(args.clang, base_ll, noinline_artifact, args.mode, args.timeout, args.opt_level)

            if not noinline_build.ok or noinline_build.size_bytes is None:
                rec['stage'] = 'noinline_ir_build'
                rec['error'] = noinline_build.error
                record_result(rec)
                continue

            callee_probs: dict[str, list[float]] = {}
            for _, edge, prob in predictions:
                callee = str(edge.get('callee', ''))
                if callee in defined:
                    callee_probs.setdefault(callee, []).append(prob)

            alwaysinline: set[str] = {c for c, ps in callee_probs.items() if max(ps) >= args.threshold}
            noinline: set[str] = set()
            if args.force_noinline_negatives:
                noinline = {c for c, ps in callee_probs.items() if max(ps) < args.threshold}

            model_ir = ir_text
            changed_always = 0
            changed_noinline = 0
            for callee in sorted(alwaysinline):
                model_ir, changed = add_attr_to_function_def(model_ir, callee, 'alwaysinline')
                changed_always += int(changed)
            for callee in sorted(noinline - alwaysinline):
                model_ir, changed = add_attr_to_function_def(model_ir, callee, 'noinline')
                changed_noinline += int(changed)

            model_ll = tmp / f'{gid}_model.ll'
            model_ll.write_text(model_ir, encoding = 'utf-8')
            model_artifact = tmp / ('model_guided.exe' if args.mode == 'executable' else 'model_guided.o')
            model_build = build_ir_variant(args.clang, model_ll, model_artifact, args.mode, args.timeout, args.opt_level)
            if not model_build.ok or model_build.size_bytes is None:
                rec['stage'] = 'model_guided_build'
                rec['error'] = model_build.error
                rec['predicted_inline_functions'] = changed_always
                rec['predicted_noinline_functions'] = changed_noinline
                record_result(rec)
                continue

            clang_run = model_run = None
            runtime_delta = None
            if args.run and args.mode == 'executable':
                clang_run = run_executable(source_baseline_artifact, args.run_args, args.repeats, args.warmups, args.timeout)
                model_run = run_executable(model_artifact, args.run_args, args.repeats, args.warmups, args.timeout)
                if not clang_run.ok or not model_run.ok:
                    rec['stage'] = 'run'
                    rec['error'] = {'clang_o2': clang_run.error if clang_run else None, 'model': model_run.error if model_run else None}
                    record_result(rec)
                    continue
                runtime_delta = 100.0 * (model_run.median_seconds - clang_run.median_seconds) / max(clang_run.median_seconds, 1e-12)

            size_delta_clang = 100.0 * (model_build.size_bytes - source_baseline.size_bytes) / max(
                source_baseline.size_bytes, 1)
            size_delta_noinline = 100.0 * (model_build.size_bytes - noinline_build.size_bytes) / max(
                noinline_build.size_bytes, 1)
            rec.update({
                'ok': True,
                'clang_o2_size_bytes': source_baseline.size_bytes,
                'model_size_bytes': model_build.size_bytes,
                'noinline_ir_size_bytes': noinline_build.size_bytes,
                'model_size_delta_pct_vs_clang_o2': size_delta_clang,
                'model_size_delta_pct_vs_noinline_ir': size_delta_noinline,
                'predicted_inline_functions': changed_always,
                'predicted_noinline_functions': changed_noinline,
                'num_predicted_edges': len(predictions),
                'threshold': args.threshold,
                'opt_level': args.opt_level,
            })
            if clang_run and model_run:
                rec.update({
                    'clang_o2_median_seconds': clang_run.median_seconds,
                    'model_median_seconds': model_run.median_seconds,
                    'model_runtime_delta_pct_vs_clang_o2': runtime_delta,
                    'clang_o2_samples': clang_run.samples,
                    'model_samples': model_run.samples,
                    'opt_level': args.opt_level,
                })
            record_result(rec)
        finally:
            if args.keep_temp:
                print(f'kept temp for {gid}: {tmp}')
            else:
                tmp_ctx.cleanup()
        last = all_results[-1]
        progress.set_postfix(
            ok=sum(1 for r in all_results if r.get('ok')),
            failed=sum(1 for r in all_results if not r.get('ok')),
            inlined=last.get('predicted_inline_functions', 0),
            delta=(
                f"{last.get('model_size_delta_pct_vs_clang_o2'):.2f}%"
                if last.get('model_size_delta_pct_vs_clang_o2') is not None
                else "n/a"
            ),
        )

    summary = summarize(all_results)
    summary_path.write_text(json.dumps(summary, indent = 2), encoding = 'utf-8')
    print(json.dumps(summary, indent=2))
    print(f'Results: {results_path}')
    print(f'Summary: {summary_path}')

if __name__ == '__main__':
    main()
