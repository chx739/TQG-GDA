"""Supervised source initialization for the CELA prefix encoder."""
from dataclasses import asdict
from hashlib import sha256
import json
import math

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.nn import BatchNorm, GINConv, GINEConv, global_add_pool, global_mean_pool, global_max_pool
from .model import make_encoder


class PrefixConvEncoder(nn.Module):
    """Two GIN/GINE layers shared by complete source graphs and CELA prefixes."""

    def __init__(self, input_dim, hidden, num_edge_types, typed_edges, *, layer_norm=False):
        super().__init__()
        self.typed_edges = typed_edges
        self.num_edge_types = num_edge_types
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        def norm():
            return nn.LayerNorm(hidden) if layer_norm else BatchNorm(hidden, allow_single_element=True)

        for width in (input_dim + 1, hidden):
            mlp = nn.Sequential(nn.Linear(width, hidden), norm(),
                                nn.ReLU(), nn.Linear(hidden, hidden))
            conv = (GINEConv(mlp, edge_dim=num_edge_types, train_eps=True) if typed_edges
                    else GINConv(mlp, train_eps=True))
            self.convs.append(conv)
            self.norms.append(norm())

    def layer_nodes(self, x, degree, edges, edge_type):
        h = torch.cat((x, degree.to(x).log1p().unsqueeze(1)), dim=1)
        edge_index = torch.cat((edges.T, edges.T.flip(0)), dim=1)
        if self.typed_edges:
            marks = F.one_hot(edge_type, self.num_edge_types).to(h)
            marks = torch.cat((marks, marks))
        layers = []
        for conv, norm in zip(self.convs, self.norms, strict=True):
            aggregated = conv(h, edge_index, marks) if self.typed_edges else conv(h, edge_index)
            h = norm(aggregated).relu()
            layers.append(h)
        return layers

    def forward(self, x, degree, edges, edge_type):
        return self.layer_nodes(x, degree, edges, edge_type)[-1]


def graph_data(graph):
    # Retain a single copy of each unordered pair. Batch offsets its endpoints.
    return Data(x=graph.x, edge_index=graph.edges.T.contiguous(), edge_type=graph.edge_type)


class SourceClassifier(nn.Module):
    """Graph-level CE head over the layer-wise pooled complete-graph embeddings."""

    def __init__(self, pre, hidden, backbone, readout='sum'):
        super().__init__()
        self.encoder = make_encoder(backbone, pre['input_dim'], hidden, pre['num_edge_types'], pre['typed_edges'])
        if readout not in ('sum', 'mean_max_concat'):
            raise ValueError(f'unknown graph readout: {readout}')
        self.readout = readout
        self.head = nn.Linear((2 if readout == 'sum' else 4) * hidden, pre['num_classes'])

    def forward(self, graphs):
        batch = Batch.from_data_list(graphs)
        x = batch.x.to(self.head.weight)
        edges = batch.edge_index.T
        degree = torch.bincount(edges.reshape(-1), minlength=len(x))
        layers = self.encoder.layer_nodes(x, degree, edges, batch.edge_type)
        pools = (global_add_pool,) if self.readout == 'sum' else (global_mean_pool, global_max_pool)
        pooled = [pool(layer, batch.batch, size=batch.num_graphs) for layer in layers for pool in pools]
        return self.head(torch.cat(pooled, dim=1))


def encoder_digest(state):
    """Hash named tensor types, shapes and contents in a stable order."""
    digest = sha256()
    for name, tensor in sorted(state.items()):
        tensor = tensor.detach().cpu().contiguous()
        header = json.dumps([name, str(tensor.dtype), list(tensor.shape)], separators=(',', ':'))
        digest.update(header.encode() + b'\0')
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _finite_state(state, context):
    if any(not tensor.isfinite().all() for tensor in state.values()):
        raise FloatingPointError(f'nonfinite {context}')


def load_warmup_encoder(encoder, checkpoint):
    if (checkpoint['version'], checkpoint['kind']) != (1, 'cela-source-warmup'):
        raise ValueError('incompatible source warmup checkpoint')
    state = checkpoint['encoder']
    _finite_state(state, 'warmup encoder')
    expected = checkpoint['encoder_sha256']
    if encoder_digest(state) != expected:
        raise ValueError('warmup encoder checksum mismatch')
    encoder.load_state_dict(state, strict=True)
    if encoder_digest(encoder.state_dict()) != expected:
        raise ValueError('loaded encoder differs from warmup weights')
    return expected


def _validation_ce(model, graphs, labels, batch_size):
    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(graphs[i:i + batch_size]).double()
                            for i in range(0, len(graphs), batch_size)])
        value = F.cross_entropy(logits, labels).item()
    if not math.isfinite(value):
        raise FloatingPointError('nonfinite warmup validation CE')
    return value


def train_warmup(task, cfg, *, readout='sum'):
    """Fit complete source graphs with ordinary CE and select earliest best source validation CE."""
    if cfg.warmup_epochs < 1:
        raise ValueError('source warmup requires positive warmup_epochs')
    train = [graph_data(graph) for graph in task.graphs['train']]
    val = [graph_data(graph) for graph in task.graphs['val']]
    train_labels, val_labels = task.labels['train'], task.labels['val']
    if not train or not val or len(train) != len(train_labels) or len(val) != len(val_labels):
        raise ValueError('warmup requires nonempty, labeled source train and validation graphs')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(cfg.seed)
        model = SourceClassifier(task.preprocessing, cfg.hidden, cfg.backbone, readout=readout)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    shuffle = torch.Generator().manual_seed(cfg.seed)
    history, best_ce = [], math.inf
    for epoch in range(1, cfg.warmup_epochs + 1):
        model.train()
        for ids in torch.randperm(len(train), generator=shuffle).split(cfg.batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model([train[i] for i in ids.tolist()]), train_labels[ids])
            if not torch.isfinite(loss):
                raise FloatingPointError('nonfinite warmup training CE')
            loss.backward()
            if any(p.grad is not None and not p.grad.isfinite().all() for p in model.parameters()):
                raise FloatingPointError('nonfinite warmup gradient')
            optimizer.step()
        _finite_state(model.state_dict(), 'warmup parameters or normalization statistics')
        value = _validation_ce(model, val, val_labels, cfg.batch_size)
        history.append(value)
        if value < best_ce:
            best_ce, best_epoch = value, epoch
            encoder = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
            head = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}
    return dict(version=1, kind='cela-source-warmup', preprocessing=task.preprocessing,
                settings=asdict(cfg), source_ids=[g.id for r in ('train', 'val') for g in task.graphs[r]],
                best_epoch=best_epoch, validation_ce=history, readout=model.readout, encoder=encoder, head=head,
                encoder_sha256=encoder_digest(encoder))


@torch.no_grad()
def warmup_predict(checkpoint, graphs):
    """Return the independent source CE baseline's natural log probabilities in input order."""
    pre, settings = checkpoint['preprocessing'], checkpoint['settings']
    with torch.random.fork_rng(devices=[]):
        model = SourceClassifier(pre, settings['hidden'], settings.get('backbone', 'pyg_gin'),
                                 readout=checkpoint.get('readout', 'sum'))
    load_warmup_encoder(model.encoder, checkpoint)
    _finite_state(checkpoint['head'], 'warmup classification head')
    model.head.load_state_dict(checkpoint['head'], strict=True)
    model.eval()
    batch_size = settings['batch_size']
    parts = []
    for i in range(0, len(graphs), batch_size):
        logits = model([graph_data(g) for g in graphs[i:i + batch_size]])
        log_p = logits.double().log_softmax(1)
        if not log_p.isfinite().all():
            raise FloatingPointError('nonfinite source warmup prediction')
        parts.append(log_p)
    return torch.cat(parts) if parts else torch.empty((0, pre['num_classes']), dtype=torch.float64)
