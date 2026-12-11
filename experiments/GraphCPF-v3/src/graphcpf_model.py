"""Frozen two-layer GINE compatible with the sealed GraphCPF-v1 checkpoints."""
import torch
from torch import nn


class AttributeEncoder(nn.Module):
    def __init__(self, cardinalities, width, continuous_scale=()):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(size, width) for size in cardinalities)
        scale = torch.as_tensor(continuous_scale, dtype=torch.float32)
        if scale.ndim != 1 or not torch.isfinite(scale).all() or (scale <= 0).any():
            raise ValueError("continuous edge scales must be positive and finite")
        self.register_buffer("continuous_scale", scale)
        self.continuous = nn.Linear(len(scale), width, bias=False) if len(scale) else None

    def forward(self, discrete, continuous):
        encoded = None
        if self.embeddings:
            if discrete is None or discrete.shape[1] != len(self.embeddings):
                raise ValueError("wrong number of discrete attribute columns")
            encoded = sum(embedding(discrete[:, i]) for i, embedding in enumerate(self.embeddings))
        elif discrete is not None:
            raise ValueError("unexpected discrete attributes")
        if self.continuous is not None:
            if continuous is None or continuous.shape[1] != len(self.continuous_scale):
                raise ValueError("wrong number of continuous edge attribute columns")
            mapped = self.continuous(continuous / self.continuous_scale)
            encoded = mapped if encoded is None else encoded + mapped
        elif continuous is not None:
            raise ValueError("unexpected continuous attributes")
        return encoded


def mean_max(node_repr, sizes):
    if not sizes or min(sizes) < 1:
        raise ValueError("empty graph")
    lengths = torch.as_tensor(sizes, device=node_repr.device)
    mean = torch.segment_reduce(node_repr, "mean", lengths=lengths, unsafe=True)
    maximum = torch.stack([chunk.amax(dim=0) for chunk in node_repr.split(sizes, dim=0)], dim=0)
    return torch.cat((mean, maximum), dim=1)


class SourceGINE(nn.Module):
    def __init__(self, node_cardinalities, edge_cardinalities, hidden_dim, continuous_scale=()):
        super().__init__()
        self.nodes = AttributeEncoder(node_cardinalities, hidden_dim)
        self.edges = AttributeEncoder(edge_cardinalities, hidden_dim, continuous_scale)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(hidden_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, hidden_dim),
                          nn.LayerNorm(hidden_dim), nn.ReLU())
            for _ in range(2)
        )
        self.C0 = nn.Linear(2 * hidden_dim, 2)

    def encode_inputs(self, graph):
        return self.nodes(graph.x, None)

    def forward_from_node_emb(self, r_v, edge_index, edge_attr, batch):
        if not len(r_v) or len(batch) != len(r_v):
            raise ValueError("invalid node batch")
        src, dst = edge_index
        edges = self.edges(edge_attr.discrete, edge_attr.continuous)
        hidden = r_v
        # GINE uses ReLU(h_u + b_uv) and a separate (1 + eps) center term (eps=0).
        for layer in self.layers:
            messages = hidden[src]
            if edges is not None:
                messages = messages + edges
            neighbors = torch.zeros_like(hidden).index_add(0, dst, messages.relu())
            hidden = layer(hidden + neighbors)
        return hidden

    def node_representations(self, graph):
        return self.forward_from_node_emb(self.encode_inputs(graph), graph.edge_index, graph.edge_attr, graph.batch)

    def classify(self, node_repr, sizes):
        return self.C0(mean_max(node_repr, sizes))

    def forward(self, graph):
        return self.classify(self.node_representations(graph), graph.sizes)

    def freeze(self):
        return self.requires_grad_(False).eval()


