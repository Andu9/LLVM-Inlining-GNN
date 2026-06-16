# Predicția deciziilor de inline folosind GNN-uri

Comenzile de mai jos trebuie rulate din directorul principal al proiectului. Căile către LLVM/Clang și LLVM test-suite trebuie adaptate local.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

```powershell
cmake -S pass -B pass\build -G Ninja `
  -DLLVM_DIR=C:\msys64\ucrt64\lib\cmake\llvm

cmake --build pass\build
```

```powershell
python scripts\prepare_llvm_test_suite.py `
  --test-suite-src C:\src\llvm-test-suite `
  --build-dir build\llvm-test-suite `
  --cmake cmake `
  --cc C:\msys64\ucrt64\bin\clang.exe `
  --cxx C:\msys64\ucrt64\bin\clang++.exe
```

```powershell
python scripts\extract_graphs.py `
  --compile-db build\llvm-test-suite\compile_commands.json `
  --out-dir data\labelled_graphs
```

```powershell
python scripts\label_graphs.py `
  --graph-dir data\labelled_graphs `
  --out-dir data\llvm_graphs
```

```powershell
python scripts\quality_labels.py `
  --compile-db build\llvm-test-suite\compile_commands.json `
  --graph-dir data\labelled_graphs `
  --out-dir data\quality_graphs_full `
  --clang C:\msys64\ucrt64\bin\clang.exe `
  --opt C:\msys64\ucrt64\bin\opt.exe `
  --mode object `
  --size-lambda 0.5 `
  --min-benefit 1.0 `
  --limit-edges-per-graph 20 `
  --ir-opt-level -O2
```

```powershell
python -m inliner_gnn.train --config configs\mlp_llvm.yaml
python -m inliner_gnn.train --config configs\gcn_llvm.yaml
python -m inliner_gnn.train --config configs\gat_llvm.yaml
```

```powershell
python -m inliner_gnn.train --config configs\mlp_quality.yaml
python -m inliner_gnn.train --config configs\gcn_quality.yaml
python -m inliner_gnn.train --config configs\gat_quality.yaml
```

```powershell
python -m inliner_gnn.evaluate --config configs\mlp_llvm.yaml --checkpoint runs\mlp_llvm\best.pt
python -m inliner_gnn.evaluate --config configs\gcn_llvm.yaml --checkpoint runs\gcn_llvm\best.pt
python -m inliner_gnn.evaluate --config configs\gat_llvm.yaml --checkpoint runs\gat_llvm\best.pt
```

```powershell
python -m inliner_gnn.evaluate --config configs\mlp_quality.yaml --checkpoint runs\mlp_quality\best.pt
python -m inliner_gnn.evaluate --config configs\gcn_quality.yaml --checkpoint runs\gcn_quality\best.pt
python -m inliner_gnn.evaluate --config configs\gat_quality.yaml --checkpoint runs\gat_quality\best.pt
```

```powershell
python scripts\model_guided_benchmark.py `
  --compile-db build\llvm-test-suite\compile_commands.json `
  --graph-dir data\quality_graphs_full `
  --checkpoint runs\mlp_quality\best.pt `
  --config configs\mlp_quality.yaml `
  --out-dir runs\mlp_quality_vs_o2_t08 `
  --mode object `
  --threshold 0.8 `
  --opt-level=-O2
```

```powershell
python scripts\model_guided_benchmark.py `
  --compile-db build\llvm-test-suite\compile_commands.json `
  --graph-dir data\quality_graphs_full `
  --checkpoint runs\gcn_quality\best.pt `
  --config configs\gcn_quality.yaml `
  --out-dir runs\gcn_quality_vs_o2_t08 `
  --mode object `
  --threshold 0.8 `
  --opt-level=-O2
```

```powershell
python scripts\model_guided_benchmark.py `
  --compile-db build\llvm-test-suite\compile_commands.json `
  --graph-dir data\quality_graphs_full `
  --checkpoint runs\gat_quality\best.pt `
  --config configs\gat_quality.yaml `
  --out-dir runs\gat_quality_vs_o2_t08 `
  --mode object `
  --threshold 0.8 `
  --opt-level=-O2
```

Pentru comparațiile cu `-Os` și `-Oz`, se schimbă doar opțiunea:

```powershell
--opt-level=-Os
```

sau

```powershell
--opt-level=-Oz
```

și se folosește un alt `--out-dir`.

Pentru analiza exemplelor individuale:

```powershell
python scripts\analyze_model_guided_examples.py
```

Rezultatele generate apar în:

```text
data/
runs/
```
