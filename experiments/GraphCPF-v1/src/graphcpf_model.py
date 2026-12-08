"""Two-layer source GINE and the occurrence-preserving composition module."""
import torch
from torch import nn
from torch.nn import functional as F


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


class Composition(nn.Module):
    def __init__(self, num_centers, channels, hidden_dim, edge_cardinalities=(), continuous_scale=()):
        super().__init__()
        self.U = nn.Parameter(torch.empty(num_centers, channels))
        self.V = nn.Parameter(torch.empty(num_centers, channels))
        nn.init.xavier_uniform_(self.U)
        nn.init.xavier_uniform_(self.V)
        self.chi = AttributeEncoder(edge_cardinalities, channels, continuous_scale)
        self.W1 = nn.Linear(2 * channels, hidden_dim, bias=False)
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.zeros_(self.W2.weight)

    def fields(self, codes, edge_index, edge_attr):
        src, dst = edge_index
        # Gather the factor rows for the at most two entries in each code.
        indices, weights = codes
        endpoint = (self.U.sigmoid()[indices] * weights[..., None]).sum(dim=1)
        center = (self.V.sigmoid()[indices] * weights[..., None]).sum(dim=1)
        arrivals = endpoint[src]
        gate = self.chi(edge_attr.discrete, edge_attr.continuous)
        if gate is not None:
            arrivals = arrivals * gate.sigmoid()
        arrivals = arrivals.to(torch.promote_types(arrivals.dtype, torch.float32))
        sums = arrivals.new_zeros(center.shape).index_add(0, dst, arrivals)
        squares = arrivals.new_zeros(center.shape).index_add(0, dst, arrivals.square())
        degree = dst.new_zeros(len(center)).index_add(0, dst, torch.ones_like(dst))
        adjacent = (degree > 0).nonzero(as_tuple=True)[0]
        wedge = (degree > 1).nonzero(as_tuple=True)[0]
        d_edge = degree[adjacent, None].to(sums.dtype)
        d_wedge = degree[wedge, None].to(sums.dtype)
        edge_values = center[adjacent] * (sums[adjacent] / d_edge)
        pair_sums = (sums[wedge].square() - squares[wedge]).clamp_min(0)
        wedge_values = center[wedge] * (pair_sums / (d_wedge * (d_wedge - 1)))
        empty = sums.new_zeros(center.shape)
        return empty.index_copy(0, adjacent, edge_values), empty.index_copy(0, wedge, wedge_values)

    def forward(self, codes, graph):
        edges, wedges = self.fields(codes, graph.edge_index, graph.edge_attr)
        return self.W2(F.gelu(self.W1(torch.cat((edges, wedges), dim=1).to(self.W1.weight.dtype))))
