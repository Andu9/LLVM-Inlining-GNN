import os
import json
import shlex
from pathlib import Path
from dataclasses import dataclass
from typing import List, Iterable

@dataclass(frozen = True)
class CompileCommand:
    directory: Path
    file: Path
    arguments: List[str]
    output: str | None = None

    @property
    def absFile(self) -> Path:
        if self.file.is_absolute():
            return self.file.resolve()
        return (self.directory / self.file).resolve()

def loadCompileDB(path: str | Path) -> list[CompileCommand]:
    DBPath = Path(path)
    entries = json.loads(DBPath.read_text())
    commands: list[CompileCommand] = []

    for entry in entries:
        directory = Path(entry['directory']).resolve()
        file = Path(entry['file'])

        if 'arguments' in entry:
            arguments = list(entry['arguments'])
        else:
            arguments = shlex.split(entry['command'], posix = False)
            arguments = [argument.strip('"').strip("'") for argument in arguments]

        commands.append(
            CompileCommand(
                directory = directory,
                file = file,
                arguments = arguments,
                output = entry.get('output'),
            )
        )
    return commands

def graphIDForCommand(command: CompileCommand, rootHint: str | Path | None = None) -> str:
    source = command.absFile
    if rootHint is not None:
        root = Path(rootHint).resolve()
        try:
            relativePath = source.relative_to(root)
        except ValueError:
            relativePath = source.name
        relativePathText = str(relativePath)
    else:
        relativePathText = source.name
    graphID = relativePathText.replace(os.sep, '_').replace('/', '_')
    return graphID.replace('.', '_')

def stripOutputFlags(args: Iterable[str]) -> list[str]:
    out: list[str] = []
    skipNext = False
    for arg in args:
        if skipNext:
            skipNext = False
            continue
        if arg == '-o':
            skipNext = True
            continue
        if arg.startswith('-o') and len(arg) > 2:
            continue
        out.append(arg)
    return out

def stripDependencyFlags(args: Iterable[str]) -> list[str]:
    out: list[str] = []
    skipNext = False
    flagsWithArgs = {'-MF', '-MT', '-MQ', '-MJ'}
    for arg in args:
        if skipNext:
            skipNext = False
            continue
        if arg in {'-MMD', '-MD', '-MP', '-MM', '-M'}:
            continue
        if arg in flagsWithArgs:
            skipNext = True
            continue
        out.append(arg)
    return out

def stripOptimizationFlags(args: Iterable[str]) -> list[str]:
    out: list[str] = []
    for arg in args:
        if arg in {'-O0', '-O1', '-O2', '-O3', '-Os', '-Oz', '-Ofast'}:
            continue
        out.append(arg)
    return out

def normalizeBaseCompileArgs(command: CompileCommand, clangBin: str = 'clang') -> list[str]:
    args = list(command.arguments)
    compilerIndex = 0
    for i, a in enumerate(args):
        name = Path(a).name.lower()
        if name in {
            'clang.exe', 'clang++.exe', 'clang-cl.exe',
            'gcc.exe', 'g++.exe', 'cc.exe', 'c++.exe',
            'clang', 'clang++', 'gcc', 'g++', 'cc', 'c++',
        }:
            compilerIndex = i
            break

    args = args[compilerIndex:]
    if args:
        args[0] = clangBin

    args = stripOutputFlags(args)
    args = stripDependencyFlags(args)
    args = stripOptimizationFlags(args)

    filtered: list[str] = []
    skipNext = False
    for i, arg in enumerate(args):
        if skipNext:
            skipNext = False
            continue
        if arg in {'-c', '-S', '-emit-llvm'}:
            continue
        if arg == '-x' and i + 1 < len(args):
            filtered.extend([arg, args[i + 1]])
            skipNext = True
            continue

        if arg == '--':
            continue
        try:
            candidate = Path(arg)
            if candidate == command.file or candidate.resolve() == command.absFile:
                continue
        except Exception:
            pass

        if str(command.file) in arg or str(command.absFile) in arg:
            continue
        filtered.append(arg)
    return filtered
