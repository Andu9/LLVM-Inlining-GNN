import json
from pathlib import Path

from typing import Callable, Optional, cast

import torch
from torch_geometric.data import Data, Dataset

NODE_FEATURE_NAMES = [
    'instr_count',
    'num_args',
    'num_bbs',
    'is_recursive',
    'num_callsites',
    'max_loop_depth',
    'is_vararg',
    'linkage',
]
EDGE_FEATURE_NAMES = [
    'loop_depth',
    'is_direct',
    'call_freq',
]

NODE_FEATURES = len(NODE_FEATURE_NAMES)
EDGE_FEATURES = len(EDGE_FEATURE_NAMES)

def loadGraph(path: str | Path) -> Data | None:
    path = Path(path)
    graph = json.loads(path.read_text())
    nodes = sorted(graph.get('nodes', []), key = lambda n: int(n['idx']))
    edges = graph.get('edges', [])
    if not nodes or not edges:
        return None

    nameToIndex = {n['name']: i for i, n in enumerate(nodes)}

    x = torch.tensor(
        [[float(n.get(feat, 0.0)) for feat in NODE_FEATURE_NAMES] for n in nodes],
        dtype = torch.float,
    )

    src = []
    dst = []
    edgeAttributes = []
    labels = []
    for edge in edges:
        caller = edge.get('caller')
        callee = edge.get('callee')
        if caller not in nameToIndex or callee not in nameToIndex:
            continue

        label = edge.get('was_inlined', -1)
        if label not in (0, 1):
            continue

        src.append(nameToIndex[caller])
        dst.append(nameToIndex[callee])
        edgeAttributes.append([float(edge.get(feat, 0.0)) for feat in EDGE_FEATURE_NAMES])
        labels.append(float(label))

    if not src:
        return None

    return Data(
        x = x,
        edge_index = torch.tensor([src, dst], dtype = torch.long),
        edge_attr = torch.tensor(edgeAttributes, dtype = torch.float),
        y = torch.tensor(labels, dtype = torch.float),
        num_nodes = len(nodes),
        graph_id = graph.get('graph_id', path.stem.replace('_callgraph', '')),
        source_file = graph.get('source_file', str(path)),
    )

class CallGraphDataset(Dataset):
    def __init__(
        self,
        root: str | Path,
        split: str | None = None,
        transform: Optional[Callable] = None,
        normalize: bool = True,
    ):
        self.rootPath = Path(root)
        self.split = split
        self.normalize = normalize
        self._data: list[Data] = []

        super().__init__(str(root), transform)
        self._setup()

    def _setup(self) -> None:
        files = sorted(self.rootPath.glob('*_callgraph.json'))
        if self.split is not None:
            splitFile = self.rootPath / 'splits.json'
            if not splitFile.exists():
                raise FileNotFoundError(f'Missing split file: {splitFile}')
            splits = json.loads(splitFile.read_text())
            wanted = set(splits[self.split])
            files = [p for p in files if p.name in wanted]

        graphs = [loadGraph(f) for f in files]
        graphs = [g for g in graphs if g is not None]

        if self.normalize and graphs:
            statsPath = self.rootPath / 'stats.pt'
            if statsPath.exists():
                stats = torch.load(statsPath)
            else:
                stats = computeStats(graphs)
                torch.save(stats, statsPath)
            graphs = [applyNorm(g, stats) for g in graphs]
        self._data = graphs

    def len(self) -> int:
        return len(self._data)

    def get(self, idx: int) -> Data:
        return self._data[idx]

    def positiveWeight(self) -> torch.Tensor:
        pos = 0.0
        neg = 0.0

        for g in self._data:
            y = cast(torch.Tensor, g.y)

            pos += float(y.sum().item())
            neg += float((y == 0).sum().item())

        return torch.tensor(neg / max(pos, 1.0), dtype = torch.float)

def computeStats(graphs: list[Data]) -> dict[str, torch.Tensor]:
    xs = [cast(torch.Tensor, g.x) for g in graphs]
    edgeAttributes = [cast(torch.Tensor, g.edge_attr) for g in graphs]

    x = torch.cat(xs, dim = 0)
    ea = torch.cat(edgeAttributes, dim = 0)

    return {
        'x_mean': x.mean(0),
        'x_std': x.std(0).clamp(min = 1e-6),
        'ea_mean': ea.mean(0),
        'ea_std': ea.std(0).clamp(min = 1e-6),
    }

def applyNorm(g: Data, stats: dict[str, torch.Tensor]) -> Data:
    out = g.clone()
    out.x = (out.x - stats['x_mean']) / stats['x_std']
    out.edge_attr = (out.edge_attr - stats['ea_mean']) / stats['ea_std']
    return out
