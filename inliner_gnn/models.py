import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Data
import torch.nn.functional as func
from torch_geometric.nn.conv import GATConv, GCNConv

from .dataset import EDGE_FEATURES, NODE_FEATURES

class EdgeHead(nn.Module):
    def __init__(self, hidden: int, edgeFeatures: int = EDGE_FEATURES, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden * 2 + edgeFeatures, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, h: Tensor, edgeIndex: Tensor, edgeAttributes: Tensor) -> Tensor:
        row, col = edgeIndex
        z = torch.cat([h[row], h[col], edgeAttributes], dim = -1)
        return self.net(z).squeeze(-1)


class MLPBaseline(nn.Module):
    def __init__(self, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(NODE_FEATURES * 2 + EDGE_FEATURES, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, data: Data) -> Tensor:
        x = data.x
        edgeIndex = data.edge_index
        edgeAttributes = data.edge_attr

        if x is None:
            raise ValueError('data.x is missing.')
        if edgeIndex is None:
            raise ValueError('data.edge_index is missing.')
        if edgeAttributes is None:
            raise ValueError('data.edge_attr is missing.')

        row, col = edgeIndex
        z = torch.cat([x[row], x[col], edgeAttributes], dim = -1)
        return self.net(z).squeeze(-1)

class GCNInliner(nn.Module):
    def __init__(self, hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        self.proj = nn.Linear(NODE_FEATURES, hidden)
        self.conv1 = GCNConv(hidden, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.dropout = dropout
        self.head = EdgeHead(hidden = hidden, dropout = dropout)

    def forward(self, data: Data) -> Tensor:
        h = func.relu(self.proj(data.x))
        h = func.relu(self.conv1(h, data.edge_index))
        h = func.dropout(h, p = self.dropout, training = self.training)
        h = func.relu(self.conv2(h, data.edge_index))
        return self.head(h, data.edge_index, data.edge_attr)

class GATInliner(nn.Module):
    def __init__(self, hidden: int = 64, heads: int = 4, dropout: float = 0.2):
        super().__init__()
        if hidden % heads != 0:
            raise ValueError('hidden must be divisible by heads')
        head_dim = hidden // heads

        self.proj = nn.Linear(NODE_FEATURES, hidden)
        self.conv1 = GATConv(hidden, head_dim, heads = heads, concat = True, edge_dim = EDGE_FEATURES, dropout = dropout)
        self.conv2 = GATConv(hidden, hidden, heads = 1, concat = False, edge_dim = EDGE_FEATURES, dropout = dropout)
        self.dropout = dropout
        self.head = EdgeHead(hidden = hidden, dropout = dropout)
        self.lastAttn = None

    def forward(self, data: Data) -> Tensor:
        h = func.relu(self.proj(data.x))
        h, (_, attn) = self.conv1(h, data.edge_index, data.edge_attr, return_attention_weights = True)
        self.lastAttn = attn.detach()
        h = func.elu(h)
        h = func.dropout(h, p = self.dropout, training = self.training)
        h = self.conv2(h, data.edge_index, data.edge_attr)
        h = func.elu(h)
        return self.head(h, data.edge_index, data.edge_attr)

def buildModel(configuration: dict) -> nn.Module:
    kind = configuration.get('model_type', 'GAT').upper()
    hidden = int(configuration.get('hidden', 64))
    dropout = float(configuration.get('dropout', 0.2))

    if kind == 'MLP':
        return MLPBaseline(hidden = hidden, dropout = dropout)
    if kind == 'GCN':
        return GCNInliner(hidden = hidden, dropout = dropout)
    if kind == 'GAT':
        return GATInliner(hidden = hidden, heads = int(configuration.get('heads', 4)), dropout = dropout)
    raise ValueError(f'Unknown model_type: {kind}')
