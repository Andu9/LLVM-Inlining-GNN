import json
import argparse
import tempfile
import subprocess
from pathlib import Path
import multiprocessing as mp

from compile_db import loadCompileDB, graphIDForCommand, normalizeBaseCompileArgs

def parseArgs() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = 'Extract call graphs from LLVM test-suite compile DB')
    p.add_argument('--compile-db', required = True)
    p.add_argument('--out-dir', required = True)
    p.add_argument('--pass-so', required = True)
    p.add_argument('--clang', default = 'clang')
    p.add_argument('--opt', default = 'opt')
    p.add_argument('--jobs', type = int, default = max(1, mp.cpu_count() // 2))
    p.add_argument('--limit', type = int)
    return p.parse_args()

def processOne(item: tuple[dict, str, str, str, str]) -> tuple[str, bool, str]:
    record, outDir, passSo, clangBin, optBin = item
    from compile_db import CompileCommand

    command = CompileCommand(
        directory = Path(record['directory']),
        file = Path(record['file']),
        arguments = record['arguments'],
        output = record.get('output'),
    )
    graphID = record['graph_id']
    outDirP = Path(outDir)
    passDirP = Path(passSo).resolve()

    with tempfile.TemporaryDirectory(prefix = 'extract-graph-') as tempDir:
        temp = Path(tempDir)
        llPath = temp / f'{graphID}.ll'

        compileArgs = normalizeBaseCompileArgs(command, clangBin = clangBin)
        compileCommand = compileArgs + [
            '-O0',
            '-fno-inline',
            '-Xclang', '-disable-llvm-passes',
            '-S', '-emit-llvm',
            str(command.absFile),
            '-o', str(llPath),
        ]
        try:
            subprocess.run(compileCommand, cwd = command.directory, check = True, capture_output = True, text = True)
        except subprocess.CalledProcessError as e:
            return graphID, False, f'clang failed: {e.stderr[:4000]}'

        try:
            subprocess.run(
                [optBin, f'-load-pass-plugin={passDirP}', '-passes=inline-graph', '-disable-output', str(llPath)],
                cwd = temp,
                check = True,
                capture_output = True,
                text = True,
            )
        except subprocess.CalledProcessError as e:
            return graphID, False, f'opt failed: {e.stderr[:4000]}'

        emitted = list(temp.glob('*_callgraph.json'))
        if not emitted:
            return graphID, False, 'pass emitted no graph json'

        graphPath = emitted[0]
        graph = json.loads(graphPath.read_text())
        graph['graph_id'] = graphID
        graph['source_file'] = str(command.absFile)
        graph['source_relpath'] = record['source_relpath']
        graph['build_directory'] = str(command.directory)

        out_path = outDirP / f'{graphID}_callgraph.json'
        out_path.write_text(json.dumps(graph, indent = 2))

        return graphID, True, str(out_path)

def main() -> None:
    args = parseArgs()
    outDirectory = Path(args.out_dir)
    outDirectory.mkdir(parents = True, exist_ok = True)

    compileDBPath = Path(args.compile_db).resolve()
    buildRoot = compileDBPath.parent
    commands = loadCompileDB(compileDBPath)
    if args.limit:
        commands = commands[:args.limit]

    items = []
    for command in commands:
        sourceRelativePath = str(command.absFile)

        try:
            sourceRelativePath = str(command.absFile.relative_to(buildRoot.parent.resolve()))
        except Exception:
            pass

        items.append(({
            'directory': str(command.directory),
            'file': str(command.file),
            'arguments': list(command.arguments),
            'output': command.output,
            'graph_id': graphIDForCommand(command, rootHint = buildRoot.parent),
            'source_relpath': sourceRelativePath,
        }, str(outDirectory), str(Path(args.pass_so).resolve()), args.clang, args.opt))

    with mp.Pool(processes = args.jobs) as pool:
        results = pool.map(processOne, items)

    ok = sum(1 for _, success, _ in results if success)
    fail = len(results) - ok
    print(f'Extracted graphs: {ok} succeeded, {fail} failed')

    failuresPaths = outDirectory / 'extract_failures.json'
    failures = [{'graph_id': gid, 'error': msg} for gid, success, msg in results if not success]
    failuresPaths.write_text(json.dumps(failures, indent=2))
    print(f'Failure log: {failuresPaths}')

if __name__ == '__main__':
    main()
