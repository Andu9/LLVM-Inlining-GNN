import argparse
from pathlib import Path

def parseArgs() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = 'Generate a setup script for LLVM test-suite')
    p.add_argument('--test-suite-src', required = True, help = 'Path to llvm-test-suite source tree')
    p.add_argument('--build-dir', required=True, help = 'Out-of-tree build directory')
    p.add_argument('--llvm-dir', help = 'Optional LLVM_DIR for CMake')
    p.add_argument('--cc', default = 'clang')
    p.add_argument('--cxx', default = 'clang++')
    p.add_argument('--cmake', default = 'cmake')
    return p.parse_args()

def main() -> None:
    args = parseArgs()
    repoRoot = Path(__file__).resolve().parent.parent
    out = repoRoot / 'scripts' / 'setup_llvm_test_suite.sh'

    LLVMDirLine = ''
    if args.llvm_dir:
        LLVMDirLine = f'  -DLLVM_DIR="{Path(args.llvm_dir).resolve()}" \\\n'

    script = f"""
        #!/usr/bin/env bash
        set -euo pipefail

        TEST_SUITE_SRC=\"{Path(args.test_suite_src).resolve()}\"
        BUILD_DIR=\"{Path(args.build_dir).resolve()}\"

        mkdir -p \"$BUILD_DIR\"
        cd \"$BUILD_DIR\"

        {args.cmake} -G Ninja \\
           -DCMAKE_C_COMPILER=\"{args.cc}\" \\
           -DCMAKE_CXX_COMPILER=\"{args.cxx}\" \\
           -DCMAKE_BUILD_TYPE=Release \\
           -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \\
           {LLVMDirLine}  \"$TEST_SUITE_SRC\"

        {args.cmake} --build . -j\"$(nproc)\"

        echo \"LLVM test-suite configured and built in $BUILD_DIR\"
        echo \"Compile DB: $BUILD_DIR/compile_commands.json\"
    """
    out.write_text(script)
    out.chmod(0o755)
    print(f'Wrote {out}')

if __name__ == '__main__':
    main()
