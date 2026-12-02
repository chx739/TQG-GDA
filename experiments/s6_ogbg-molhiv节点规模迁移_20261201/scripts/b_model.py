"""Strict S6B OGB projection, exact prefix CELA training and order marginalization.

Atom features use the official 119 OGB categories, shared with S6B GINE. Candidate strata cross the
unordered pair of source-fitted atom buckets with all five OGB proposal marks.
Only visible prefix bonds enter GINE and only their endpoints determine degree.
The prior also receives the declared graph budget (n, m). Directed OGB reciprocal
records collapse to one pair in canonical lexicographic order before permutation.
"""
from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from scipy.stats import rankdata
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from cela.artifacts import digest
from cela.data import Graph
from cela.model import Model, Trace, _cell_lse, edge_log_probs, source_loss
from cela.pipeline import ensemble, orders
from cela.structure import NUM_TOKENS, Prefix, block_bounds, pair_ids, prefix_layout


SEED = 3405
BATCH = 16
# Limit simultaneous complete pair tables, especially for the H3 upper tail.
PAIR_BUDGET = 4096
SOURCE_INPUTS = "2b548b1559e63968c93e7ae57d8cd1de70c7c52c1d1eded5710f9fba509edf1c"


class Dataset:
    def __init__(self, runA):
        path = Path(runA)
        if digest(path / "INPUTS.json") != SOURCE_INPUTS:
            raise ValueError("Expected the Phase A native-order source input seal")
        assets = json.loads((path / "INPUTS.json").read_bytes())
        for name, checksum in assets.items():
            if digest(path / name) != checksum:
                raise ValueError(f"Phase A input differs: {name}")
        self.roles = json.loads((path / "data/roles.json").read_bytes())
        self.labels = {int(k): v for k, v in json.loads((path / "data/source_labels.json").read_bytes()).items()}
        train, val = self.roles["train"], self.roles["val"]
        self._allowed = {gid for ids in self.roles.values() for gid in ids}
        if (set(self.labels) != set(train + val) or (len(train), len(val)) != (8225, 2056)
                or set(self.labels.values()) != {0, 1}):
            raise ValueError("The label grant must cover exactly the registered H1 train and val roles")
        with np.load(path / "data/graphs.npz", allow_pickle=False) as raw:
            self.atom = raw["x"][:, 0].copy()
            self.node_ptr, self.edge_ptr = raw["node_ptr"], raw["edge_ptr"]
            directed = raw["edge_index"]
            marks = raw["edge_attr"][:, 0]
            if (not np.array_equal(directed[:, ::2], directed[::-1, 1::2])
                    or not np.array_equal(marks[::2], marks[1::2]) or np.any(self.edge_ptr % 2)):
                raise ValueError("Mismatched reciprocal OGB bond entries")
            self.edges = np.sort(directed[:, ::2].T, axis=1)
            self.marks = marks[::2].copy()
        self.bond_ptr = self.edge_ptr // 2
        # Only the frozen source-training IDs fit features or the loss normalization.
        nodes = np.concatenate([self.atom[self.node_ptr[i]:self.node_ptr[i + 1]] for i in train])
        values, counts = np.unique(nodes, return_counts=True)
        common = values[np.lexsort((values, -counts))[:4]].tolist()
        if common != [5, 7, 6, 15]:
            raise ValueError("Expected C/O/N/S as the source-training atom buckets")
        self.mean_edges = float(np.diff(self.bond_ptr)[train].mean())
        self.pre = dict(dataset="ogbg-molhiv", fit_ids=train, node_values=list(range(119)),
                        train_observed_node_values=values.tolist(), common_types=common, typed_edges=True,
                        num_classes=2, class_values=[0, 1], num_edge_types=5, edge_values=list(range(5)),
                        input_dim=119, atom_columns=[0], bond_columns=[0],
                        mean_source_edges=self.mean_edges, group_by_path=False)

    @lru_cache(maxsize=12288)
    def graph(self, gid):
        if gid not in self._allowed:
            raise ValueError(f"Graph {gid} is outside the registered S6B roles")
        lo, hi = self.node_ptr[gid:gid + 2]
        atom = self.atom[lo:hi]
        x = np.zeros((len(atom), self.pre["input_dim"]), dtype=np.float32)
        x[np.arange(len(atom)), atom] = 1
        lo, hi = self.bond_ptr[gid:gid + 2]
        edges, marks = self.edges[lo:hi], self.marks[lo:hi]
        seq = np.lexsort((edges[:, 1], edges[:, 0]))
        return Graph(str(gid), torch.from_numpy(x), torch.from_numpy(atom),
                     torch.from_numpy(edges[seq]), torch.from_numpy(marks[seq]))


def make_model(ds, device):
    pre = ds.pre
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(SEED)
        model = Model(pre["input_dim"], 2, pre["num_edge_types"], pre["common_types"],
                      hidden=128, blocks=4, typed_edges=True, backbone="pyg_gin_layernorm",
                      group_by_path=False)
    return model.to(device)


@dataclass
class Block:
    layout: Prefix
    edges: np.ndarray
    marks: np.ndarray
    removed: np.ndarray
    tail: np.ndarray
    observed_marks: np.ndarray
    fraction: float


def _blocks(graph, order, model):
    n, m = len(graph.x), len(graph.edges)
    seq = np.asarray(order)
    if seq.shape != (m,) or seq.dtype.kind not in "iu" or not np.array_equal(np.sort(seq), np.arange(m)):
        raise ValueError("Expected one complete edge permutation")
    edges, marks = graph.edges.numpy()[seq], graph.edge_type.numpy()[seq]
    if len(marks) and (marks.min() < 0 or marks.max() >= model.num_edge_types):
        raise ValueError("Bond mark outside frozen OGB vocabulary")
    coarse = np.full(n, len(model.common_types), dtype=np.int64)
    for i, value in enumerate(model.common_types):
        coarse[graph.node_type.numpy() == value] = i
    u, v = np.triu_indices(n, 1)
    real = pair_ids(edges[:, 0], edges[:, 1], n)
    live = np.ones(len(u), dtype=bool)
    for start, stop in block_bounds(m, model.blocks):
        rows = np.flatnonzero(live)
        layout = prefix_layout(n, edges[:start], u[rows], v[rows], coarse,
                               len(model.common_types) + 1, group_by_path=False)
        removed = np.searchsorted(rows, real[start:stop])
        keep = np.ones(len(rows), dtype=bool)
        keep[removed] = False
        # The suffix is only used to restore masses and select the observed numerator.
        yield Block(layout, edges[:start], marks[:start], removed, np.flatnonzero(keep),
                    marks[start:stop], start / m)
        live[real[start:stop]] = False


def _pool_nodes(x, counts):
    mean = torch.segment_reduce(x, "mean", lengths=counts)
    rows = torch.arange(len(counts), device=x.device).repeat_interleave(counts, output_size=len(x))
    # torch 2.5 segment_reduce(max) duplicates a negative incoming gradient at
    # every tied maximum. scatter_reduce(amax) splits it equally like Tensor.amax.
    maxval = x.new_full(mean.shape, -torch.inf).scatter_reduce(
        0, rows[:, None].expand_as(x), x, reduce="amax")
    return torch.cat((mean, maxval), 1)


def _offsets(counts):
    return np.r_[0, np.cumsum(counts)]


def _batch_block(model, entries, x, budget, node_counts):
    """Encode disjoint prefixes together, keeping every mass/stratum local to its graph."""
    def ids(a):
        return torch.as_tensor(a, device=x.device, dtype=torch.long)

    layouts = [e.layout for e in entries]
    ns = _offsets(node_counts)
    ps = _offsets([len(t.u) for t in layouts])
    gs = _offsets([len(t.group_key) for t in layouts])
    def join(name):
        return np.concatenate([getattr(t, name) for t in layouts])
    def offset_join(name, offsets):
        return np.concatenate([getattr(t, name) + off for t, off in zip(layouts, offsets)])
    layout = Prefix(offset_join("u", ns), offset_join("v", ns), join("degree"), join("token"),
                    offset_join("group", gs), join("group_key"), join("group_count"), join("token_count"))
    edges = np.concatenate([e.edges + off for e, off in zip(entries, ns)])
    marks = np.concatenate([e.marks for e in entries])
    h = model.encoder(x, x.new_tensor(layout.degree), ids(edges), ids(marks))
    fraction = x.new_tensor([e.fraction for e in entries]).unsqueeze(1)
    context = torch.cat((_pool_nodes(h, ids(node_counts)), budget, fraction), 1)
    sample = np.arange(len(entries))
    scores, a, cells, _ = model._scores(layout, h, context,
                                        pair_graph=ids(np.repeat(sample, np.diff(ps))),
                                        group_graph=ids(np.repeat(sample, np.diff(gs))))
    sizes = np.array([len(e.removed) for e in entries])
    observed = np.concatenate([e.removed + off for e, off in zip(entries, ps)])
    tail = ids(np.concatenate([e.tail + off for e, off in zip(entries, ps)]))
    nr_marks = model.num_edge_types
    mass = _cell_lse(scores[tail].flatten(), cells[tail].flatten(), int(gs[-1]) * nr_marks * NUM_TOKENS)
    # Each reverse step adds one complete pair per active graph. Distinct marks and
    # disjoint graph offsets guarantee unique scatter indices, including on CUDA.
    # At step j the reverse cache represents all candidates still legal before j.
    step_ptr = _offsets(sizes)
    restore = [observed[step_ptr[:-1][sizes > j] + j] for j in range(max(sizes))]
    flat = ids(np.concatenate(restore))
    keys = cells[flat].split([len(r) for r in restore])
    values = scores[flat].split([len(r) for r in restore])
    history = []
    for key, value in reversed(list(zip(keys, values))):
        key = key.flatten()
        mass = mass.scatter(0, key, torch.logaddexp(mass[key], value.flatten()))
        history.append(mass)
    hist = torch.stack(history[::-1]).view(len(history), -1, NUM_TOKENS)
    obs = ids(observed)
    mark = ids(np.concatenate([e.observed_marks for e in entries]))
    chosen = cells[obs, mark]
    true_k = chosen // NUM_TOKENS - ids(np.repeat(gs[:-1] * nr_marks, sizes))
    true_j = chosen % NUM_TOKENS
    true_u = scores[obs, mark]
    parts = []
    for i, size in enumerate(sizes):
        local = slice(gs[i] * nr_marks, gs[i+1] * nr_marks)
        steps = slice(step_ptr[i], step_ptr[i+1])
        parts.append((hist[:size, local], a[local], true_k[steps], true_j[steps], true_u[steps]))
    return parts


def batch_traces(model, graphs, permutations):
    """One exact trace per graph/order; no pooling or normalizer crosses graph IDs."""
    if len(graphs) != len(permutations) or not graphs:
        raise ValueError("Expected nonempty paired graphs and permutations")
    if len(graphs) == 1:
        return [model.trace(graphs[0], permutations[0])]
    plans = [list(_blocks(g, order, model)) for g, order in zip(graphs, permutations)]
    node_counts = np.asarray([len(g.x) for g in graphs])
    x = torch.cat([g.x for g in graphs]).to(model.w)
    lengths = torch.as_tensor(node_counts, device=x.device)
    budgets = x.new_tensor([[math.log1p(n), math.log1p(m), m / max(1, n*(n-1)//2)]
                            for n, m in zip(node_counts, [len(g.edges) for g in graphs])])
    first, activation, last = model.prior_head
    h = activation(first(torch.cat((_pool_nodes(model.prior_node(x), lengths), budgets), 1)))
    prior = F.linear(h, last.weight).double()
    prior = (prior - prior.amax(1, keepdim=True)) + (last.bias.double() - last.bias.double().amax())
    blocks = [[] for _ in graphs]
    for b in range(max(map(len, plans))):
        active = [i for i, plan in enumerate(plans) if len(plan) > b]
        if len(active) == len(graphs):
            x_active, active_budget = x, budgets
        else:
            x_active = torch.cat([graphs[i].x for i in active]).to(model.w)
            active_budget = budgets[active]
        parts = _batch_block(model, [plans[i][b] for i in active], x_active,
                             active_budget, node_counts[active])
        for i, entry in zip(active, parts):
            blocks[i].append(entry)
    traces_out = []
    for i, parts in enumerate(blocks):
        if not parts:
            traces_out.append(model.trace(graphs[i], permutations[i]))
            continue
        max_k = max(len(a) for _, a, *_ in parts)
        w = torch.cat([F.pad(w, (0, 0, 0, max_k-len(a)), value=-torch.inf) for w, a, *_ in parts])
        a = torch.cat([F.pad(a, (0, 0, 0, max_k-len(a))).expand(len(w), -1, -1) for w, a, *_ in parts])
        k, j, u = [torch.cat(tensors) for tensors in zip(*(p[2:] for p in parts))]
        traces_out.append(Trace(prior[i], w, a, k, j, u))
    return traces_out


def iter_traces(model, graph, gid, phase, count):
    """Stream complete traces in permutation order, limiting simultaneous pair tables."""
    if graph.id != str(gid) or count < 1:
        raise ValueError("Invalid graph identity or order count")
    perms = list(orders(graph, SEED, phase, count))
    step = max(1, PAIR_BUDGET // max(1, math.comb(len(graph.x), 2)))
    for start in range(0, count, step):
        part = perms[start:start + step]
        yield from batch_traces(model, [graph] * len(part), part)


def traces(model, graph, gid, phase, count):
    return list(iter_traces(model, graph, gid, phase, count))


def epoch(model, ds, optimizer, epoch_index, *, on_batch=None):
    """Use the legacy continuous epoch shuffle and train/{zero-based epoch} edge order."""
    if type(epoch_index) is not int or epoch_index < 1:
        raise ValueError("epoch_index is one-based")
    train = ds.roles["train"]
    shuffle = torch.Generator().manual_seed(SEED)
    for _ in range(epoch_index):
        perm = torch.randperm(len(train), generator=shuffle)
    model.train()
    processed = 0
    epoch_loss = model.w.new_zeros((), dtype=torch.float64)
    for batch in perm.split(BATCH):
        ids = [train[i] for i in batch.tolist()]
        graphs = [ds.graph(gid) for gid in ids]
        perms = [next(orders(g, SEED, f"train/{epoch_index - 1}", 1)) for g in graphs]
        optimizer.zero_grad(set_to_none=True)
        losses = torch.stack([source_loss(t, ds.labels[gid], ds.mean_edges, lambda_g=1.)
                              for t, gid in zip(batch_traces(model, graphs, perms), ids)])
        losses.mean().backward()
        norms = [p.grad.detach().abs().amax() for p in model.parameters() if p.grad is not None]
        if not torch.isfinite(torch.stack(norms)).all() or not torch.isfinite(losses).all():
            raise FloatingPointError("Nonfinite source objective or parameter gradient")
        optimizer.step()
        epoch_loss += losses.detach().sum()
        processed += len(ids)
        if on_batch is not None:
            on_batch(processed)
    if processed != len(train):
        raise RuntimeError("Incomplete source training epoch")
    return float(epoch_loss / processed)


def _rank_metrics(labels, scores):
    # Ascending thresholds and tied scores match sklearn's non-interpolated AP
    # and full precision_recall_curve, with the terminal (recall=0,precision=1).
    y, s = np.asarray(labels), np.asarray(scores)
    pos, neg = int(y.sum()), int((1-y).sum())
    if not pos or not neg or not np.isfinite(s).all():
        raise ValueError("Both source classes and finite scores are required")
    ranks = rankdata(s, method="average")
    order = np.argsort(-s, kind="stable")
    end = np.r_[np.flatnonzero(np.diff(s[order])), len(y)-1]
    tp = np.cumsum(y[order])[end]
    recall = np.r_[0., tp / pos]
    precision = np.r_[1., tp / (end + 1)]
    return dict(graphs=len(y), positives=pos, positive_fraction=pos/len(y),
                roc_auc=float((ranks[y == 1].sum()-pos*(pos+1)/2)/(pos*neg)),
                average_precision=float(np.diff(recall) @ precision[1:]),
                pr_auc_trapezoid=float(np.diff(recall) @ ((precision[1:] + precision[:-1]) * .5)))


@torch.no_grad()
def validate(model, ds, *, on_graph=None):
    model.eval()
    rows = []
    edge_count = 0
    val = ds.roles["val"]
    for gid in val:
        graph, label = ds.graph(gid), ds.labels[gid]
        ts = traces(model, graph, gid, "validation", 8)
        logp = ensemble(ts, None, None, 0.)[0]
        edge, token = [], []
        for t in ts:
            step = torch.arange(len(t.true_k), device=t.true_k.device)
            observed_group = t.log_w[step, t.true_k]
            edge.append(-edge_log_probs(t)[:, label].sum())
            token.append((observed_group.logsumexp(1) - observed_group[step, t.true_j]).sum())
        rows.append(torch.stack((logp[1]-logp[0], -logp[label], torch.stack(edge).mean(),
                                 torch.stack(token).mean())).cpu().tolist())
        edge_count += len(graph.edges)
        if on_graph is not None:
            on_graph(len(rows))
    scores, ce, edge, token = np.asarray(rows).T
    if not np.isfinite(rows).all() or (token < -1e-8).any() or (edge < token-1e-8).any():
        raise ArithmeticError("Invalid source validation scores or structure losses")
    labels = [ds.labels[gid] for gid in val]
    pred = scores > 0
    y = np.asarray(labels)
    result = _rank_metrics(labels, scores)
    result.update(classification_nll=float(ce.mean()), accuracy=float(np.mean(pred == y)),
                  balanced_accuracy=float((pred[y == 1].mean() + (~pred[y == 0]).mean()) / 2),
                  graph_count=len(rows), edge_count=edge_count, edge_nll_per_graph=float(edge.mean()),
                  token_nll_per_graph=float(token.mean()),
                  edge_nll_per_step=float(edge.sum()/edge_count) if edge_count else None,
                  token_nll_per_step=float(token.sum()/edge_count) if edge_count else None)
    return scores.tolist(), result
