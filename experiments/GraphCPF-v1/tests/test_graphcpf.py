"""GraphCPF numerical, protocol, and OS isolation tests over synthetic graphs."""
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch
from torch.nn import functional as F

EXPERIMENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENT / "src"))

from graphcpf_core import (SourceCoordinates, fit_coordinates, graph_balanced_weighted_median, masked_representations,
                           recovery, sample_masks, weighted_kmeans, weighted_median)
from graphcpf_data import EdgeAttributes, Graph, GraphInputs, batch_graphs
from graphcpf_entry import code_bytes, data_assets, hash_bytes, json_bytes
from graphcpf_label_io import read_labels
from graphcpf_model import AttributeEncoder, Composition, SourceGINE, mean_max
from graphcpf_pipeline import expected_artifacts
from graphcpf_score import aggregate_units, evaluate_logits
from graphcpf_storage import adapter_name, atomic_write, checkpoint_name, directions, unit_name
from graphcpf_train import (PairedSchedule, PairedStep, accumulate_pair, adapt_pair, adapted_logits,
                            evaluate, make_adapter, make_source, pair_modules, train_source)


@pytest.fixture(autouse=True, scope="session")
def deterministic_torch():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7291)


def path_graph(count, attrs=False):
    x = (torch.arange(count) % 5)[:, None]
    sources = torch.arange(max(0, count - 1))
    edge = torch.stack((sources, sources + 1))
    features = EdgeAttributes(torch.stack((sources % 3, sources % 2), dim=1)) if attrs else EdgeAttributes()
    return Graph(x, edge, features)


def formal_plan():
    return json.loads((EXPERIMENT / "configs/plan.json").read_bytes())


def small_plan():
    plan = formal_plan()
    plan["source_train"].update(epochs=2, batch_size=3, hidden_dim=8)
    plan["graphcpf"].update(K=4, R=3, epochs=2, batch_size=3, bootstrap_replicates=50)
    return plan


def test_registered_categories_keep_source_preprocessing_and_embeddings_bit_identical(tmp_path):
    plan = small_plan()
    plan.update(raw=str(tmp_path), graph_count=4,
                node_categories=[[9, 4, 7, 2]], edge_categories=[[13, 8, 5], [2, 6]])
    (tmp_path / "Mutagenicity_graph_indicator.txt").write_bytes(b"1\n1\n2\n2\n3\n3\n4\n4\n")
    (tmp_path / "Mutagenicity_A.txt").write_bytes(b"3,4\n1,2\n5,6\n7,8\n8,7\n4,3\n2,1\n6,5\n")
    nodes = tmp_path / "Mutagenicity_node_labels.txt"
    edges = tmp_path / "Mutagenicity_edge_labels.txt"
    nodes.write_bytes(b"2\n9\n4\n7\n7\n4\n9\n2\n")
    edges.write_bytes(b"8,6\n5,2\n13,6\n5,2\n5,2\n8,6\n5,2\n13,6\n")

    source_ids = [1]
    target_ids = [2]
    first = GraphInputs(plan)
    initial_source = first.graphs(source_ids)
    initial_target = first.graphs(target_ids)
    # Remove the categories that occurred only in the other two domains.
    nodes.write_bytes(b"4\n7\n4\n7\n7\n4\n4\n7\n")
    edges.write_bytes(b"8,6\n8,6\n13,6\n8,6\n8,6\n8,6\n8,6\n13,6\n")
    second = GraphInputs(plan)
    new_source = second.graphs(source_ids)
    model = make_source(plan).freeze()
    for old, new in ((initial_source, new_source), (initial_target, second.graphs(target_ids))):
        left, right = batch_graphs(old, "cpu"), batch_graphs(new, "cpu")
        assert torch.equal(left.x, right.x)
        assert torch.equal(left.edge_index, right.edge_index)
        assert torch.equal(left.edge_attr.discrete, right.edge_attr.discrete)
        assert torch.equal(model.encode_inputs(left), model.encode_inputs(right))
        assert torch.equal(model.edges(left.edge_attr.discrete, None), model.edges(right.edge_attr.discrete, None))
        assert torch.equal(model.node_representations(left), model.node_representations(right))
    assert new_source[0].x.tolist() == [[1], [2]]
    assert new_source[0].edge_attr.discrete.tolist() == [[1, 1], [1, 1]]

    initial_checkpoint = train_source(initial_source, np.array([1]), plan, 42, "cpu")
    new_checkpoint = train_source(new_source, np.array([1]), plan, 42, "cpu")
    assert initial_checkpoint["source_ce"] == new_checkpoint["source_ce"]
    for section in ("model", "coordinates"):
        for key, value in initial_checkpoint[section].items():
            actual = new_checkpoint[section][key]
            assert torch.equal(value, actual) if isinstance(value, torch.Tensor) else value == actual

    # An invalid value affects validation only when its graph is requested.
    nodes.write_bytes(b"3\n7\n4\n7\n7\n4\n4\n7\n")
    edges.write_bytes(b"8,6\n8,6\n13,6\n8,99\n8,99\n8,6\n8,6\n13,6\n")
    invalid = GraphInputs(plan)
    assert torch.equal(invalid.graphs(source_ids)[0].x, new_source[0].x)
    assert torch.equal(invalid.graphs(source_ids)[0].edge_attr.discrete, new_source[0].edge_attr.discrete)
    with pytest.raises(ValueError, match="node category outside the registered vocabulary"):
        invalid.graphs([0])
    with pytest.raises(ValueError, match="edge category outside the registered vocabulary"):
        invalid.graphs([3])


def test_source_coordinates_are_graph_balanced_and_use_weighted_temperature():
    hidden = [torch.tensor([[0., 0.]]), torch.tensor([[2., 4.], [4., 4.], [6., 4.]])]
    inputs = [torch.tensor([[10., 5.]]), torch.tensor([[0., 1.], [1., 2.], [2., 3.]])]
    settings = small_plan()["graphcpf"]
    coordinates = fit_coordinates(hidden, inputs, settings, seed=21)
    torch.testing.assert_close(coordinates.mu, torch.tensor([2., 2.]))
    torch.testing.assert_close(coordinates.r_bar, torch.tensor([5.5, 3.5]))
    torch.testing.assert_close(coordinates.sigma, torch.tensor((14 / 3) ** .5))
    hs = ((torch.cat(hidden) - coordinates.mu) / coordinates.sigma).numpy()
    centers = coordinates.centers.numpy()
    distances = np.sort(((hs[:, None] - centers) ** 2).sum(axis=2), axis=1)
    weights = [Fraction(1, 2), *[Fraction(1, 6)] * 3]
    assert coordinates.tau == pytest.approx(weighted_median(distances[:, 1] - distances[:, 0], weights))
    assert weighted_median(np.array([3., 1., 2.]), np.array([.6, .2, .2])) == 3.


def test_graph_balanced_median_preserves_exact_mass_just_above_half(monkeypatch):
    sizes = (79, 43, 19, 53, 73, 23, 37, 29, 61, 1)
    zeros = (12, 42, 5, 35, 28, 16, 34, 9, 39, 0)
    groups = [np.r_[np.zeros(count), np.ones(size - count)] for size, count in zip(sizes, zeros)]
    gaps = np.concatenate(groups)
    mass = sum(Fraction(count, size) for size, count in zip(sizes, zeros)) / len(sizes)
    assert mass - Fraction(1, 2) == Fraction(1, 3759285162022730)
    assert graph_balanced_weighted_median(gaps, sizes) == 0.0
    weights = np.concatenate([np.full(size, 1 / (len(sizes) * size)) for size in sizes])
    assert weighted_median(gaps, weights) == 0.0
    assert weighted_median([1., 0.], [Fraction(1, 3), Fraction(1, 3)]) == 0.0

    def symmetric_centers(standardized, *_):
        middle = standardized[0, 0]
        return np.array([[middle - .125], [middle + .125]])

    monkeypatch.setattr("graphcpf_core.weighted_kmeans", symmetric_centers)
    embeddings = [torch.from_numpy(group[:, None]) for group in groups]
    settings = small_plan()["graphcpf"]
    assert fit_coordinates(embeddings, embeddings, settings, 0).tau == settings["tau_min"]


def test_weighted_kmeans_and_primitive_edge_cases():
    x = np.array([[0., 0.], [0., 0.], [4., 0.], [8., 0.]])
    weights = np.array([.15, .10, .25, .5])
    centers = weighted_kmeans(x, weights, 9, 50, 217)
    assert len(centers) == 3
    np.testing.assert_array_equal(np.sort(centers[:, 0]), [0, 4, 8])
    np.testing.assert_array_equal(centers, weighted_kmeans(x, weights, 9, 50, 217))
    np.testing.assert_array_equal(weighted_kmeans(x, weights, 1, 50, 217), [[5., 0.]])
    h = torch.tensor([[5., 5.], [5., 5.]])
    coordinates = fit_coordinates([h], [h], small_plan()["graphcpf"], 3)
    assert coordinates.sigma.item() == pytest.approx(1e-6)
    assert coordinates.tau == 1e-3
    i, q = coordinates.code(h)
    assert i.tolist() == [[0], [0]] and q.tolist() == [[1.], [1.]]


def test_code_uses_index_to_break_ties_and_keeps_top_two():
    coordinates = SourceCoordinates(torch.zeros(2), torch.tensor(1.), torch.zeros(2),
                                    torch.tensor([[-1., 0.], [1., 0.], [0., 1.]]), .001)
    i, w = coordinates.code(torch.tensor([[0., 0.], [100., 1.]]))
    assert i.tolist() == [[0, 1], [1, 2]]
    torch.testing.assert_close(w, torch.tensor([[.5, .5], [1., 0.]]))


def test_mean_max_splits_signed_gradients_across_tied_maxima():
    devices = ("cpu", "cuda") if os.getenv("GRAPHCPF_TEST_CUDA") == "1" else ("cpu",)
    for device in devices:
        for upstream_grad in (1.0, -1.0):
            node_repr = torch.tensor([[3.0], [3.0], [1.0]], device=device, requires_grad=True)
            maximum = mean_max(node_repr, (3,))[:, 1]
            (gradient,) = torch.autograd.grad(maximum, node_repr, torch.full_like(maximum, upstream_grad))
            expected = node_repr.new_tensor([[upstream_grad / 2], [upstream_grad / 2], [0.0]])
            assert torch.equal(gradient, expected), (device, upstream_grad, gradient)
            assert gradient.sum().item() == upstream_grad


def test_zero_init_and_classification_gradient_through_frozen_head():
    torch.manual_seed(141)
    graphs = [path_graph(5, attrs=True), path_graph(3, attrs=True)]
    graph = batch_graphs(graphs, "cpu")
    base = SourceGINE([5], [3, 2], 8).freeze()
    before = {key: value.clone() for key, value in base.state_dict().items()}
    frozen = base.node_representations(graph)
    coords = fit_coordinates(list(frozen.split(graph.sizes)), list(base.encode_inputs(graph).split(graph.sizes)),
                             small_plan()["graphcpf"], 12)
    module = Composition(len(coords.centers), 4, 8, [3, 2])
    assert not base.training and not base.C0.training
    assert torch.equal(base(graph), adapted_logits(base, module, coords, graph, frozen))
    optimizer = torch.optim.AdamW(module.parameters(), lr=.01)
    for _ in range(2):
        optimizer.zero_grad()
        loss = F.cross_entropy(adapted_logits(base, module, coords, graph, frozen), torch.tensor([0, 1]))
        loss.backward()
        assert module.W2.weight.grad.abs().sum() > 0
        optimizer.step()
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in base.parameters())
    assert all(torch.equal(value, before[name]) for name, value in base.state_dict().items())
    assert module.U.grad.abs().sum() > 0
    assert module.V.grad.abs().sum() > 0
    assert all(embedding.weight.grad.abs().sum() > 0 for embedding in module.chi.embeddings)


def test_distinct_neighbor_edge_and_wedge_equations_and_degree_boundaries():
    edges = torch.tensor([[0, 1, 1, 2, 0, 1, 3], [1, 0, 2, 1, 1, 1, 3]])
    graph = Graph(torch.zeros(4, 1, dtype=torch.long), edges)
    assert {tuple(edge) for edge in graph.edge_index.T.tolist()} == {(0, 1), (1, 0), (1, 2), (2, 1)}
    assert graph.edge_index.shape[1] == 4
    module = Composition(3, 1, 2)
    endpoint = torch.tensor([.2, .4, .8])
    center = torch.tensor([.3, .5, .7])
    with torch.no_grad():
        module.U[:, 0] = endpoint.logit()
        module.V[:, 0] = center.logit()
        module.W2.weight.fill_(1.)
    codes = (torch.tensor([[0], [1], [2], [1]]), torch.ones(4, 1))
    e, t = module.fields(codes, graph.edge_index, graph.edge_attr)
    torch.testing.assert_close(e[:, 0], torch.tensor([.12, .25, .28, 0.]))
    torch.testing.assert_close(t[:, 0], torch.tensor([0., .08, 0., 0.]))
    output = module(codes, batch_graphs([graph], "cpu"))
    assert torch.count_nonzero(output[3]) == 0
    output.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in module.parameters())


def test_edge_attributes_are_symmetric_multicolumn_and_continuous_with_fixed_scale():
    graph = Graph(torch.arange(2)[:, None], torch.tensor([[1, 0, 1], [0, 1, 0]]),
                  EdgeAttributes(torch.tensor([[1, 0]] * 3), torch.tensor([[6.]] * 3)))
    assert graph.edge_attr.discrete.tolist() == [[1, 0], [1, 0]]
    assert graph.edge_attr.continuous.tolist() == [[6.], [6.]]
    module = Composition(1, 1, 2, [2, 2], continuous_scale=[3.])
    with torch.no_grad():
        module.U.zero_()
        module.V.zero_()
        module.chi.embeddings[0].weight[:, 0] = torch.tensor([0., 1.])
        module.chi.embeddings[1].weight[:, 0] = torch.tensor([2., 0.])
        module.chi.continuous.weight.fill_(2.)
    expected = torch.sigmoid(torch.tensor(1. + 2. + (6. / 3.) * 2.))
    e, t = module.fields((torch.zeros(2, 1, dtype=torch.long), torch.ones(2, 1)),
                         graph.edge_index, graph.edge_attr)
    torch.testing.assert_close(e, (.25 * expected).expand(2, 1))
    assert t.count_nonzero() == 0
    assert AttributeEncoder([], 2)(None, None) is None
    with pytest.raises(ValueError, match="parallel edges"):
        Graph(torch.arange(2)[:, None], torch.tensor([[0, 1], [1, 0]]),
              EdgeAttributes(torch.tensor([[1, 0], [1, 1]])))


@pytest.mark.parametrize("size", [1, 4])
def test_edgeless_and_single_node_graphs_keep_baseline_after_training(size):
    item = Graph(torch.zeros(size, 1, dtype=torch.long), torch.empty(2, 0, dtype=torch.long))
    graph = batch_graphs([item], "cpu")
    source = SourceGINE([5], [], 8).freeze()
    module = Composition(1, 2, 8)
    with torch.no_grad():
        module.W2.weight.fill_(1.)
    masks = sample_masks([item], .15, np.random.default_rng(0))
    assert masks == ((),)
    hidden = source.node_representations(graph)
    coords = fit_coordinates([hidden], [source.encode_inputs(graph)], small_plan()["graphcpf"], 5)
    assert recovery(source, module, coords, graph, masks) is None
    assert torch.equal(source(graph), adapted_logits(source, module, coords, graph, hidden))


def test_empty_graph_raises():
    with pytest.raises(ValueError, match="empty graph"):
        path_graph(0)
    with pytest.raises(ValueError, match="empty graph batch"):
        batch_graphs([], "cpu")


def test_mask_reruns_messages_and_recovery_has_equal_graph_weights():
    torch.manual_seed(197)
    items = [path_graph(4), path_graph(10)]
    graph = batch_graphs(items, "cpu")
    model = SourceGINE([5], [], 8).freeze()
    hidden = model.node_representations(graph)
    coordinates = fit_coordinates(list(hidden.split(graph.sizes)), list(model.encode_inputs(graph).split(graph.sizes)),
                                  small_plan()["graphcpf"], 1)
    mask = ((1,), (2, 3))
    h_mask, indices = masked_representations(model, coordinates, graph, mask)
    assert indices.tolist() == [1, 6, 7]
    assert not torch.allclose(h_mask[0], hidden[0])  # Unmasked neighbor of the masked node.
    assert not torch.allclose(h_mask[2], hidden[2])
    assert not h_mask.requires_grad
    module = Composition(len(coordinates.centers), 2, 8)
    target = ((hidden[indices] - h_mask[indices]) / coordinates.sigma).square()
    expected = (target[:1].mean() + target[1:].mean()) / 2
    torch.testing.assert_close(recovery(model, module, coordinates, graph, mask), expected)


def test_masks_avoid_isolated_nodes_keep_visible_input_and_floor_counts():
    isolated = Graph(torch.zeros(3, 1, dtype=torch.long), torch.tensor([[0, 0], [1, 0]]))
    masks = sample_masks([isolated, path_graph(2), path_graph(20)], .15, np.random.default_rng(127))
    assert masks[0] in ((0,), (1,))
    assert len(masks[1]) == 1
    assert len(masks[2]) == 3
    assert len(sample_masks([path_graph(2)], 1., np.random.default_rng(0))[0]) == 1


def test_paired_alignment_is_effective_at_optimizer_updates(monkeypatch):
    import graphcpf_train as training

    torch.manual_seed(337)
    plan = small_plan()
    plan["edge_categories"] = [[0, 1, 2], [0, 1]]
    source, target = [path_graph(n, True) for n in (3, 4, 5, 6)], [path_graph(n, True) for n in range(7, 15)]
    model = SourceGINE([5], [3, 2], 8).freeze()
    batch = batch_graphs(source, "cpu")
    full = model.node_representations(batch)
    coordinates = fit_coordinates(list(full.split(batch.sizes)), list(model.encode_inputs(batch).split(batch.sizes)),
                                  plan["graphcpf"], 1)
    modules = pair_modules(coordinates, plan, np.random.SeedSequence(12), "cpu")
    for name, value in modules["B"].state_dict().items():
        assert torch.equal(value, modules["C"].state_dict()[name])
    assert modules["B"].W2.weight is not modules["C"].W2.weight

    seen = []
    original = training.recovery

    def observe(base, module, stats, graph, masks, hidden=None):
        seen.append((id(base), id(module), id(stats.centers), stats.tau, graph.sizes, masks,
                     None if hidden is None else id(graph)))
        return original(base, module, stats, graph, masks, hidden)

    monkeypatch.setattr(training, "recovery", observe)
    logits, diag, fitted = adapt_pair(model, coordinates, source, np.array([0, 1, 0, 1]),
                                     target, plan, 0, 0, 1, "cpu")
    assert diag["steps_per_epoch"] == 3 and diag["optimizer_steps"] == 6
    assert diag["zero_init_max_abs_error"] == {"source": {"B": 0., "C": 0.}, "target": {"B": 0., "C": 0.}}
    assert len(seen) == 4 * 6
    assert all(item[0] == id(model) and item[2:4] == (id(coordinates.centers), coordinates.tau) for item in seen)
    assert len({item[1] for item in seen}) == 2
    for i in range(0, len(seen), 4):
        b_source, b_alt, c_source, c_target = seen[i:i + 4]
        assert b_source[4:] == c_source[4:]
        assert len(b_alt[4]) == len(c_target[4])
        assert max(b_alt[4]) <= 6 < min(c_target[4])
    assert [row["learning_rate"] for row in diag["trajectory"]["B"]] == [
        row["learning_rate"] for row in diag["trajectory"]["C"]]
    assert set(logits) == {"A", "B", "C"} and len(logits["C"]) == len(target)
    assert set(fitted["adapters"]) == {"B", "C"}

    schedule = PairedSchedule(source, target, plan["graphcpf"], np.random.SeedSequence(15))
    steps = [step for _ in range(8) for step in schedule.epoch()]
    assert {i for step in steps[:3] for i in step.source} == set(range(len(source)))
    assert {i for step in steps[:3] for i in step.target} == set(range(len(target)))
    assert any(dict(zip(step.source, step.source_masks))[i] != mask
               for step in steps for i, mask in zip(step.source_alt, step.source_alt_masks)
               if i in step.source)
    assert any(len(step.target) != len(step.source) for step in steps)
    tiny_schedule = PairedSchedule(source[:2], target, plan["graphcpf"], np.random.SeedSequence(13))
    first = next(tiny_schedule.epoch())
    assert len(first.source_alt) == len(first.target) == 3
    assert len(set(first.source_alt)) == 2


def test_metrics_stable_at_extreme_logits_and_undefined_auc():
    logits = np.array([[1000., -1000.], [-1000., 1000.], [0., 0.], [0., 0.]])
    scores = evaluate_logits(logits, np.array([0, 1, 1, 0]))
    assert scores == {"ACC": 75., "AUC": 87.5, "NLL": pytest.approx(np.log(2) / 2)}
    assert evaluate_logits(logits, np.zeros(4, dtype=int))["AUC"] is None


@pytest.mark.parametrize("source_masks,target_masks", [
    (((1,), (0,)), ((1,), (0,), (2,))),
    (((), ()), ((1,), (0,), (2,))),
    (((1,), (0,)), ((), (), ())),
    (((), ()), ((), (), ())),
])
def test_microbatch_gradients_keep_effective_batch_and_recovery_weights(source_masks, target_masks):
    plan = small_plan()
    plan["edge_categories"] = []
    source = [path_graph(3), path_graph(5)]
    target = [path_graph(4), path_graph(6), path_graph(7)]
    model = SourceGINE([5], [], 8).double().freeze()
    graphs = batch_graphs(source, "cpu")
    hidden = model.node_representations(graphs)
    coordinates = fit_coordinates(list(hidden.split(graphs.sizes)), list(model.encode_inputs(graphs).split(graphs.sizes)),
                                  plan["graphcpf"], 1)
    step = PairedStep((0, 1), (0, 1, 2), (0, 1, 0), source_masks, target_masks, ((), (1,), ()))
    left = pair_modules(coordinates, plan, np.random.SeedSequence(31), "cpu")
    right = pair_modules(coordinates, plan, np.random.SeedSequence(31), "cpu")
    with torch.no_grad():
        for module in (*left.values(), *right.values()):
            module.double()
            module.W2.weight.fill_(0.1)
    labels = torch.tensor([0, 1])
    full = accumulate_pair(model, left, coordinates, source, target, labels, step, plan["graphcpf"], 64, "cpu")
    split = accumulate_pair(model, right, coordinates, source, target, labels, step, plan["graphcpf"], 1, "cpu")
    for variant in ("B", "C"):
        _, first, second, combined = full[variant]
        valid = [value for value in (first, second) if value is not None]
        assert combined == (sum(valid) / len(valid) if valid else 0.)
        assert split[variant] == pytest.approx(full[variant], abs=1e-12)
        for p_full, p_split in zip(left[variant].parameters(), right[variant].parameters()):
            torch.testing.assert_close(p_full.grad, p_split.grad, atol=1e-12, rtol=1e-10)


def test_checkpoint_bootstrap_preserves_paired_target_directions():
    plan = small_plan()
    by_unit = {}
    for s, t in directions(plan):
        by_unit[s, t] = []
        for seed in plan["seeds"]:
            # The two targets cancel seed deviations only when a checkpoint's whole cluster moves together.
            first, second, last = [target for source, target in directions(plan) if source == s]
            sign = {first: 1, second: -1, last: 0}[t]
            acc = 50 + sign * seed
            table = {"A": {"ACC": 50., "AUC": None, "NLL": 2.},
                     "B": {"ACC": 50., "AUC": None, "NLL": 2.},
                     "C": {"ACC": acc, "AUC": None, "NLL": 1.}}
            delta = {"Delta_target": {"ACC": acc - 50, "AUC": None, "NLL": -1.},
                     "Delta_overall": {"ACC": acc - 50, "AUC": None, "NLL": -1.},
                     "Delta_source_v1": {"ACC": 0., "AUC": None, "NLL": 0.}}
            by_unit[s, t].append({"metrics": table, "delta": delta})
    aggregate = aggregate_units(plan, by_unit)
    macro = aggregate["strata"]["macro"]["delta"]["Delta_target"]
    assert macro["ACC"]["ci95"] == [0., 0.]
    assert (macro["ACC"]["wins"], macro["ACC"]["ties"], macro["ACC"]["losses"]) == (4, 4, 4)
    assert macro["AUC"]["unavailable"] == 12 and macro["AUC"]["ci95"] is None
    assert macro["NLL"]["wins"] == 12
    assert aggregate["strata"]["source_M0"]["delta"]["Delta_target"]["ACC"]["ci95"] == [0., 0.]


def make_synthetic_experiment(tmp_path):
    repo = tmp_path / "repo"
    root = repo / "experiments/GraphCPF-v1"
    (repo / "data").mkdir(parents=True)
    raw = tmp_path / "synthetic_raw"
    raw.mkdir()
    shutil.copytree(EXPERIMENT, root, ignore=shutil.ignore_patterns("results", "reports", "logs", "__pycache__"))
    plan = small_plan()
    plan.update(raw=str(raw), graph_count=18, node_categories=[[0, 1, 2, 3, 4]], edge_categories=[[0, 1, 2]])
    rosters = {0: [3, 0, 1, 2], 1: [8, 4, 6, 7, 5], 2: [9, 10, 11], 3: [17, 15, 12, 13, 14, 16]}
    for domain, ids in rosters.items():
        np.save(repo / "data" / f"idx_Mutagenicity_{domain}.npy", np.asarray(ids))
    indicators, nodes, edges, attrs = [], [], [], []
    offset = 1
    for graph_id in range(plan["graph_count"]):
        count = 1 + graph_id % 8
        indicators.extend([graph_id + 1] * count)
        nodes.extend((graph_id + n) % 5 for n in range(count))
        for i in range(count - 1):
            edges.extend((f"{offset+i}, {offset+i+1}", f"{offset+i+1}, {offset+i}"))
            attrs.extend([(graph_id + i) % 3] * 2)
        offset += count
    for field, rows in (("graph_indicator", indicators), ("node_labels", nodes), ("A", edges),
                        ("edge_labels", attrs), ("graph_labels", [gid % 2 for gid in range(plan["graph_count"])])):
        (raw / f"Mutagenicity_{field}.txt").write_text("".join(f"{value}\n" for value in rows))
    plan["pins"] = {key: hash_bytes(path.read_bytes()) for key, path in data_assets(repo, plan).items()}
    (root / "configs/plan.json").write_bytes(json_bytes(plan))
    return root, raw / "Mutagenicity_graph_labels.txt", plan, rosters


@pytest.fixture
def synthetic(tmp_path):
    experiment = make_synthetic_experiment(tmp_path)
    yield experiment
    root, label_path, _, _ = experiment
    shutil.rmtree(root.parents[1])
    shutil.rmtree(label_path.parent)


def launch(root, *args, forbid_label=None, ok=True):
    env = dict(os.environ, GRAPHCPF_PYTHON=sys.executable, CUBLAS_WORKSPACE_CONFIG=":4096:8")
    if forbid_label is None:
        argv = [str(root / "scripts/run.sh")]
    else:
        runner = """import os, runpy, sys
entry, labels, *args = sys.argv[1:]
def audit(event, values):
    if event == 'open' and isinstance(values[0], (str, bytes)) and os.fsdecode(values[0]) == labels:
        raise AssertionError('label opened before validation')
sys.addaudithook(audit)
sys.argv = [entry, *args]
runpy.run_path(entry, run_name='__main__')
"""
        argv = [sys.executable, "-IB", "-c", runner, str(root / "src/graphcpf_entry.py"), str(forbid_label)]
    out = subprocess.run([*argv, *args], cwd=root, env=env, capture_output=True, text=True, timeout=235)
    if ok:
        assert out.returncode == 0, f"{out.stdout}\n{out.stderr}"
    else:
        assert out.returncode != 0, out.stdout
        assert "label opened before validation" not in out.stderr, out.stderr
    return out


def test_positional_label_reader_touches_only_authorized_records(tmp_path, monkeypatch):
    path = tmp_path / "labels.txt"
    path.write_bytes(b"0\n?\n1\n!\n")
    offsets = []
    pread = os.pread

    def record(fd, n, offset):
        offsets.append((n, offset))
        return pread(fd, n, offset)

    monkeypatch.setattr(os, "pread", record)
    assert read_labels(path, [2, 0], [0, 2], [1, 3], 4).tolist() == [1, 0]
    assert offsets == [(2, 4), (2, 0)]
    with pytest.raises(PermissionError):
        read_labels(path, [0, 1], [0, 1], [1, 3], 4)
    assert offsets == [(2, 4), (2, 0)]


@pytest.mark.parametrize("role", ["coordinator", "source"])
def test_linux_landlock_denies_real_file_reads_and_allows_same_directory_assembly(synthetic, role):
    root, labels, plan, _ = synthetic
    results = root / "results"
    shards = results / "source_labels"
    shards.mkdir(parents=True)
    for domain in plan["domains"]:
        atomic_write(shards / f"M{domain}.json", b"synthetic shard", mode=0o600)
    stage = results / ".blind-test"
    for domain in plan["domains"]:
        own = stage / f"M{domain}"
        own.mkdir(parents=True)
        (own / "input").write_text(str(domain))
        (own / "child").mkdir()
    candidate = results / ".assemble-test"
    candidate.mkdir()
    code = """import errno, json, os, sys
from pathlib import Path
root, stage, candidate, labels = map(Path, sys.argv[2:6])
sys.path.insert(0, str(root / 'src'))
from graphcpf_protection import isolate_coordinator, isolate_source, protected_paths, check_denied
from graphcpf_storage import atomic_write
from graphcpf_entry import code_bytes
plan = json.loads((root / 'configs/plan.json').read_bytes())
raw, shards = protected_paths(root, plan)
assert raw == labels and raw.is_file()
role = sys.argv[1]
if role == 'coordinator':
    isolate_coordinator(root, stage, candidate, code_bytes(root), plan)
    check_denied([labels, *shards.values()])
    assert (stage / 'M2/input').read_bytes() == b'2'
    os.rename(candidate, root / 'results/blind')
    destination = root / 'results/blind/sealed'
else:
    isolate_source(root, stage, 1, code_bytes(root), plan)
    check_denied([labels, shards[0], shards[2], shards[3], stage / 'M2/input'])
    assert shards[1].read_bytes() == b'synthetic shard'
    assert (stage / 'M1/input').read_bytes() == b'1'
    destination = stage / 'M1/sealed'
try:
    os.replace(stage / 'M1/input', stage / 'M1/child/illegal')
except OSError as error:
    assert error.errno == errno.EXDEV
else:
    raise AssertionError('cross-directory reparenting bypassed Landlock')
atomic_write(destination, b'complete')
assert destination.read_bytes() == b'complete'
print('ISOLATED', role)
"""
    out = subprocess.run([sys.executable, "-IB", "-c", code, role, str(root), str(stage), str(candidate), str(labels)],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip() == f"ISOLATED {role}"


def synthetic_seal(synthetic):
    root, _, plan, rosters = synthetic
    sealed = root / "results/blind"
    sealed.mkdir(parents=True)
    reports = root / "reports"
    reports.mkdir()
    hashes = {}
    for name, _ in expected_artifacts(plan).items():
        if name.endswith(".pt"):
            contents = name.encode()
            (sealed / name).write_bytes(contents)
            hashes[name] = hash_bytes(contents)
    for seed in plan["seeds"]:
        for s, t in directions(plan):
            name = unit_name(seed, s, t)
            contents = json_bytes({
                "schema": 1, "seed": seed, "source": s, "target": t, "ids": rosters[t],
                "checkpoint_sha256": hashes[checkpoint_name(seed, s)],
                "adapter_sha256": hashes[adapter_name(seed, s, t)],
                "logits": {variant: [[0., 1.]] * len(rosters[t]) for variant in ("A", "B", "C")},
                "diagnostics": {"zero_init_max_abs_error": {"target": {"B": 0., "C": 0.}},
                                "tau": .4, "primitive_count": 5, "optimizer_steps": 2},
            })
            (sealed / name).write_bytes(contents)
            hashes[name] = hash_bytes(contents)
    manifest = {"schema": 1, "pins": plan["pins"], "artifacts": hashes,
                "code": {name: hash_bytes(contents) for name, contents in code_bytes(root).items()}}
    contents = json_bytes(manifest)
    (reports / "blind_manifest.json").write_bytes(contents)
    (sealed / "manifest.json").write_bytes(contents)
    return sealed, reports, hash_bytes(contents)


def test_tamper_checks_run_before_any_label_open(synthetic):
    root, labels, plan, _ = synthetic
    sealed, reports, digest = synthetic_seal(synthetic)
    cases = {
        reports / "blind_manifest.json": "blind manifest SHA-256 mismatch",
        sealed / "manifest.json": "internal blind manifest mismatch",
        sealed / unit_name(0, 0, 1): "blind artifact SHA-256 mismatch",
        sealed / checkpoint_name(0, 0): "blind artifact SHA-256 mismatch",
        sealed / adapter_name(0, 0, 1): "blind artifact SHA-256 mismatch",
        root / ".gitignore": "GraphCPF code SHA-256 mismatch",
        root / "src/graphcpf_score.py": "GraphCPF code SHA-256 mismatch",
        root / "configs/plan.json": "GraphCPF code SHA-256 mismatch",
        root / "tests/test_graphcpf.py": "GraphCPF code SHA-256 mismatch",
        root / "docs/EXPERIMENT_DESIGN.md": "GraphCPF code SHA-256 mismatch",
        root / "scripts/run.sh": "GraphCPF code SHA-256 mismatch",
        **{path: "unlabeled asset pin mismatch" for path in data_assets(root.parents[1], plan).values()},
    }
    for path, error in cases.items():
        original = path.read_bytes()
        path.write_bytes(original + b"\n ")
        out = launch(root, "score", "--blind-sha256", digest, forbid_label=labels, ok=False)
        assert error in out.stderr, (path, out.stderr)
        path.write_bytes(original)
    for invalid_digest, expected in [("garbage", "external lowercase"), ("0" * 64, "blind manifest SHA-256 mismatch")]:
        out = launch(root, "verify", "--blind-sha256", invalid_digest, forbid_label=labels, ok=False)
        assert expected in out.stderr
    rogue = sealed / "unexpected"
    rogue.write_bytes(b"unexpected record")
    out = launch(root, "score", "--blind-sha256", digest, forbid_label=labels, ok=False)
    assert "blind artifact inventory mismatch" in out.stderr
    rogue.unlink()
    # Even a newly hashed seal cannot change the registered graph roster or checkpoint association.
    into = sealed / unit_name(0, 0, 1)
    unit = json.loads(into.read_bytes())
    unit["ids"].reverse()
    into.write_bytes(json_bytes(unit))
    manifest = json.loads((reports / "blind_manifest.json").read_bytes())
    manifest["artifacts"][into.name] = hash_bytes(into.read_bytes())
    content = json_bytes(manifest)
    (reports / "blind_manifest.json").write_bytes(content)
    (sealed / "manifest.json").write_bytes(content)
    out = launch(root, "score", "--blind-sha256", hash_bytes(content), forbid_label=labels, ok=False)
    assert "inconsistent blind unit" in out.stderr
    assert not (reports / "results_aggregate.json").exists()


def test_interrupted_publication_recovers_without_overwriting_existing_outputs(synthetic):
    root, _, plan, _ = synthetic
    sealed, reports, digest = synthetic_seal(synthetic)
    saved = {path.name: path.read_bytes() for path in sealed.iterdir()}
    shards = root / "results/source_labels"
    shards.mkdir()
    for s in plan["domains"]:
        atomic_write(shards / f"M{s}.json", b"unusable on purpose", mode=0o600)
    (reports / "blind_manifest.json").unlink()
    assert launch(root, "blind", "--device", "cpu").stdout.strip() == f"BLIND FREEZE {digest}"
    assert {path.name: path.read_bytes() for path in sealed.iterdir()} == saved
    launch(root, "score", "--blind-sha256", digest)
    expected_outputs = {name: (reports / name).read_bytes()
                        for name in ("results_aggregate.json", "REPORT.md", "diagnostic_manifest.json")}
    (reports / "REPORT.md").unlink()
    (reports / "diagnostic_manifest.json").unlink()
    assert launch(root, "score", "--blind-sha256", digest).stdout.strip() == f"SCORED {digest} units=36"
    for name, content in expected_outputs.items():
        assert (reports / name).read_bytes() == content
    (reports / "REPORT.md").write_bytes(b"broken output")
    for stage in ("verify", "score"):
        out = launch(root, stage, "--blind-sha256", digest, ok=False)
        assert "differs byte-for-byte" in out.stderr
    assert (reports / "REPORT.md").read_bytes() == b"broken output"


def assert_reloaded_logits_match_seal(sealed, manifest, plan, rosters, device):
    data = GraphInputs(plan)
    target_graphs = {target: data.graphs(ids) for target, ids in rosters.items()}
    for seed in plan["seeds"]:
        for source, target in directions(plan):
            adapter_file = adapter_name(seed, source, target)
            checkpoint_file = checkpoint_name(seed, source)
            checkpoint = torch.load(sealed / checkpoint_file, weights_only=True)
            fitted = torch.load(sealed / adapter_file, weights_only=True)
            unit = json.loads((sealed / unit_name(seed, source, target)).read_bytes())
            assert (fitted["schema"], fitted["seed"], fitted["source"], fitted["target"]) == (1, seed, source, target)
            assert fitted["checkpoint_sha256"] == manifest["artifacts"][checkpoint_file]
            assert unit["adapter_sha256"] == manifest["artifacts"][adapter_file]
            assert fitted["coordinates"]["tau"] == checkpoint["coordinates"]["tau"]
            for field in ("mu", "sigma", "r_bar", "centers"):
                assert fitted["coordinates"][field].device.type == "cpu"
                assert torch.equal(fitted["coordinates"][field], checkpoint["coordinates"][field])
            model = make_source(plan)
            model.load_state_dict(checkpoint["model"])
            model.to(device).freeze()
            coordinates = SourceCoordinates(**fitted["coordinates"]).to(device)
            assert set(fitted["adapters"]) == {"B", "C"}
            adapters = {}
            for variant, state in fitted["adapters"].items():
                assert all(value.device.type == "cpu" for value in state.values())
                adapter = make_adapter(plan, coordinates)
                adapter.load_state_dict(state)
                adapters[variant] = adapter.to(device).eval()
            logits, _ = evaluate(model, adapters, coordinates, target_graphs[target],
                                 plan["graphcpf"]["batch_size"], device)
            for variant in ("B", "C"):
                np.testing.assert_allclose(logits[variant], unit["logits"][variant], atol=1e-6, rtol=0,
                                           err_msg=f"{adapter_file} {variant}")


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_synthetic_cli_prepare_blind_score_verify(synthetic, device, monkeypatch):
    if device == "cuda" and os.getenv("GRAPHCPF_TEST_CUDA") != "1":
        pytest.skip("set GRAPHCPF_TEST_CUDA=1 after selecting an idle GPU")
    if device == "cuda":
        monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        assert torch.cuda.is_available()
    root, labels, plan, rosters = synthetic
    for s in plan["domains"]:
        out = launch(root, "prepare-source", "--source", str(s))
        assert out.stdout.strip() == f"SOURCE READY M{s} graphs={len(rosters[s])}"
        path = root / "results/source_labels" / f"M{s}.json"
        assert path.stat().st_mode & 0o777 == 0o600
        assert json.loads(path.read_bytes()) == {"schema": 1, "source": s, "ids": rosters[s],
                                               "labels": [graph_id % 2 for graph_id in rosters[s]]}

    out = launch(root, "blind", "--device", device)
    word, stage, digest = out.stdout.strip().split()
    assert (word, stage) == ("BLIND", "FREEZE")
    reports = root / "reports"
    sealed = root / "results/blind"
    manifest_bytes = (reports / "blind_manifest.json").read_bytes()
    assert hash_bytes(manifest_bytes) == digest
    assert (sealed / "manifest.json").read_bytes() == manifest_bytes
    manifest = json.loads(manifest_bytes)
    assert manifest["pins"] == plan["pins"]
    assert len(list(sealed.glob("checkpoint-*.pt"))) == 12
    assert len(list(sealed.glob("adapter-*.pt"))) == 36
    assert len(list(sealed.glob("unit-*.json"))) == 36
    assert {path.name for path in (root / "results").iterdir()} == {"blind", "source_labels", ".graphcpf.lock"}
    unit = json.loads((sealed / unit_name(1, 2, 3)).read_bytes())
    assert unit["ids"] == rosters[3]
    assert set(unit["logits"]) == {"A", "B", "C"}
    assert all(np.asarray(values).shape == (len(rosters[3]), 2) for values in unit["logits"].values())
    assert "labels" not in unit
    diag = unit["diagnostics"]
    assert diag["zero_init_max_abs_error"] == {"source": {"B": 0., "C": 0.}, "target": {"B": 0., "C": 0.}}
    assert diag["optimizer_steps"] == 4
    assert len(diag["trajectory"]["C"]) == 2
    assert diag["final"]["target"]["primitive_coverage"] <= diag["primitive_count"]
    assert diag["final"]["source"]["models"]["B"]["residual_norm"]["max"] >= 0.
    assert_reloaded_logits_match_seal(sealed, manifest, plan, rosters, device)
    assert launch(root, "blind", "--device", device).stdout.strip() == f"BLIND FREEZE {digest}"

    out = launch(root, "score", "--blind-sha256", digest)
    assert out.stdout.strip() == f"SCORED {digest} units=36"
    aggregate = json.loads((reports / "results_aggregate.json").read_bytes())
    assert len(aggregate["units"]) == 36
    assert len(aggregate["directions"]) == 12
    assert aggregate["strata"]["upscale"]["directions"] == aggregate["strata"]["downscale"]["directions"] == 6
    for name in ("Delta_target", "Delta_overall", "Delta_source_v1"):
        assert aggregate["strata"]["macro"]["delta"][name]["ACC"]["ci95"] is not None
    assert len(json.loads((reports / "diagnostic_manifest.json").read_bytes())["units"]) == 36
    assert launch(root, "verify", "--blind-sha256", digest).stdout.strip() == (
        f"INDEPENDENT VERIFY {digest} units=36 rescored=True")
    artifact = sealed / adapter_name(1, 2, 3)
    artifact.write_bytes(artifact.read_bytes() + b"tampered")
    for stage in ("score", "verify"):
        out = launch(root, stage, "--blind-sha256", digest, forbid_label=labels, ok=False)
        assert f"blind artifact SHA-256 mismatch for {artifact.name}" in out.stderr
