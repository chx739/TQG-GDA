"""Replay the registered P1-001 H permutations with frozen structural offsets."""

import argparse
from hashlib import sha256
import json
import math
import os
from pathlib import Path

# Each process owns a graph. Keep BLAS, PyTorch and OpenMP at one thread each.
if __name__ == '__main__':
    for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[_name] = '1'

import torch

from cela import pipeline
from cela.artifacts import digest, output_file, read_json
from legacy.s2_20261126.scripts import fixed_run, full_workers

from ..scripts import inputs, protocol, units
from . import response_gradient


RUN = protocol.FORMAL
DEFAULT_OUTPUT = Path(__file__).resolve().parent / 'p1-001' / 'h-response-gradient'
FREEZE_SHA = '6d32b7491141c2ca6d993da0f650a22bdcd00a5694076ac4e63d7edb40705352'
LOG_ODDS_ATOL = 1e-9
ORDERS = 8


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_formal():
    plan = protocol.registration(RUN, create=False)
    require(digest(RUN / 'FROZEN.json') == FREEZE_SHA
            and read_json(RUN / 'FINAL.json')['freeze_sha256'] == FREEZE_SHA,
            'P1-001 formal prediction freeze differs')
    frozen = read_json(RUN / 'FROZEN.json')
    require(frozen['kind'] == 'p1-global-freeze' and frozen['protocol'] == plan['protocol']
            and frozen['evaluation_slots'] == 9760 and frozen['units'] == 30
            and frozen['config_sha256'] == digest(RUN / 'config.json')
            and frozen['protocol_sha256'] == digest(RUN / 'protocol.json')
            and frozen['inputs_sha256'] == digest(RUN / 'inputs/inputs.json'),
            'P1-001 frozen inputs or matrix differ')
    return plan, frozen


def load_source(plan, frozen, setting, seed):
    # Verify the selected CELA checkpoint directly against SOURCE and the global
    # freeze. This avoids opening score artifacts, source label sidecars or any
    # source validation examples when inspecting the selected model.
    cfg = inputs.source(RUN, plan, setting, seed, labels=False)
    identity = units.source_identity(RUN, cfg, setting, seed)
    root = units.source_dir(RUN, setting, seed)
    seal_path = root / 'SOURCE.json'
    sealed_sha = frozen['sources'][f'{setting}/P1-seed{seed}']
    require(digest(seal_path) == sealed_sha, f'SOURCE seal differs at {root}')
    seal = read_json(seal_path)
    checkpoint_sha = seal['files']['cela/source.pt']
    path = root / 'cela' / 'source.pt'
    require(seal['identity'] == identity and digest(path) == checkpoint_sha,
            f'Frozen CELA checkpoint or identity differs at {root}')
    cp = torch.load(path, map_location='cpu', weights_only=True)
    opts = pipeline.Settings(**cfg['settings'])
    pre = cp['preprocessing']
    require(cp['kind'] == 'cela-source' and cp['method'] == 'cela'
            and cp['source_identity'] == identity and cp['settings'] == cfg['settings']
            and opts.inference_orders == ORDERS
            and cp['source_ids'] == identity['train_ids'] + identity['val_ids']
            and list(map(str, pre['fit_ids'])) == identity['train_ids']
            and pre['class_values'] == frozen['class_values'][setting] == [0, 1],
            f'Frozen CELA model lineage differs at {root}')
    model = pipeline.make_model(pre, opts)
    model.load_state_dict(cp['model'], strict=True)
    return opts, identity, root, checkpoint_sha, cp, model.eval().requires_grad_(False)


def _check_endpoints(record, expected):
    gid = expected['id']
    require(record['id'] == gid and record['order_sha256'] == expected['order_sha256'],
            f'H prediction ID or permutations differ for graph {gid}')
    logp = expected['log_probability']
    for mode, field in [('zero', 'zero_log_odds'), ('structural_only', 'adapted_log_odds')]:
        sealed = logp[mode][1] - logp[mode][0]
        replayed = record['graph'][field]
        require(math.isclose(replayed, sealed, rel_tol=0, abs_tol=LOG_ODDS_ATOL),
                f'{mode} H log odds differ on graph {gid}: {replayed} vs sealed {sealed}')


@torch.no_grad()
def _replay_graph(expected):
    model, opts, graphs, eta, components = full_workers._state
    graph = graphs[expected['id']]
    orders = list(pipeline.orders(graph, opts.seed, 'predict', ORDERS))
    order_sha = sha256(torch.stack(orders).numpy().astype('<i8', copy=False).tobytes()).hexdigest()
    require(order_sha == expected['order_sha256'], f'Frozen predict orders differ on H graph {graph.id}')
    traces = [model.trace(graph, order) for order in orders]
    result, per_order = response_gradient.analyze_traces(traces, eta, components)
    require(len(per_order) == ORDERS, f'Incomplete order results for H graph {graph.id}')
    row = dict(id=graph.id, order_sha256=order_sha, graph=result,
               orders=[dict(order_index=i, **stats) for i, stats in enumerate(per_order)])
    _check_endpoints(row, expected)
    return row


def _records_hash(rows):
    return sha256(json.dumps(rows, sort_keys=True, allow_nan=False, separators=(',', ':')).encode()).hexdigest()


def verify_shard(path, metadata, predictions):
    obj = read_json(path)
    rows = obj.pop('records')
    require(obj.pop('records_sha256') == _records_hash(rows) and obj == metadata,
            f'Saved shard provenance or payload checksum differs at {path}')
    for row, pred in zip(rows, predictions, strict=True):
        _check_endpoints(row, pred)
        require([v['order_index'] for v in row['orders']] == list(range(ORDERS)),
                f'Saved order indices differ at {path} on graph {pred["id"]}')


def replay_unit(setting, seed, domain, plan, frozen, source, output, workers, code_hashes):
    opts, identity, root, checkpoint_sha, cp, model = source
    target_cfg, target = units.deployment_identity(RUN, plan, setting, seed, domain, identity, root)
    fit_id = target['fit_id']
    out = units.direction_dir(RUN, setting, seed, domain)
    seal_sha = frozen['directions'][fit_id]
    require(digest(out / 'DIRECTION.json') == seal_sha, f'Direction differs from formal freeze: {fit_id}')
    # Authenticates adaptation.json, the pre-H adaptation freeze, predictions,
    # original rosters and the linkage back to the same source checkpoint.
    _, fit = units.verified_direction(out, target, opts)
    h = list(map(str, frozen['H'][f'{setting}/t{domain}']))
    require(target['prediction_ids'] == h and target['ids'] == list(map(str, frozen['A'][f'{setting}/t{domain}'])),
            f'Direction A/H roster differs from P1-001 freeze: {fit_id}')
    modes = fit['modes']
    params = modes['structural_only']
    require(fit['mode_status']['structural_only'] == 'fitted'
            and params['nu'] == [0., 0.] and modes['zero']['nu'] == [0., 0.]
            and all(v == 0 for v in modes['zero']['eta']), f'Unexpected structural or native fit at {fit_id}')
    predictions = read_json(out / 'predictions.json')['records']
    require([row['id'] for row in predictions] == h, f'Sealed H prediction order differs: {fit_id}')
    files = read_json(out / 'DIRECTION.json')['files']
    metadata = dict(schema_version=1, setting=setting, source=plan['source'], target=domain, seed=seed,
                    fit_id=fit_id, freeze_sha256=FREEZE_SHA, direction_sha256=seal_sha,
                    adaptation_sha256=files['adaptation.json'], predictions_sha256=files['predictions.json'],
                    source_seal_sha256=target['source_sha256'], checkpoint_sha256=checkpoint_sha,
                    eta=params['eta'], components=params['components'], **code_hashes)
    path = output / setting / f'P1-P{domain}' / f'seed{seed}.json'
    require(not path.resolve().is_relative_to(RUN.parent.resolve()), 'Output would enter the formal results tree')
    if path.exists():
        verify_shard(path, metadata, predictions)
        print(f'{fit_id} verified {len(h)} saved graphs', flush=True)
        return
    print(f'{fit_id} replaying {len(h)} graphs', flush=True)
    graphs = fixed_run._load_role(target_cfg, 'H', cp, h)
    state = model, opts, graphs, params['eta'], params['components']
    rows = list(full_workers.graph_work(_replay_graph, state, predictions, workers))
    require([row['id'] for row in rows] == h, f'Incomplete H replay at {fit_id}')
    shard = dict(metadata, records_sha256=_records_hash(rows), records=rows)
    try:
        with output_file(path) as temp:
            with temp.open('w', encoding='utf-8') as stream:
                json.dump(shard, stream, separators=(',', ':'), allow_nan=False)
                stream.write('\n')
    except FileExistsError:
        # Another invocation can complete the identical unit while this one runs.
        pass
    verify_shard(path, metadata, predictions)
    print(f'{fit_id} verified {len(h)} graphs, {ORDERS * len(h)} permutations', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--workers', type=int, default=16, help='forked CPU workers per direction')
    parser.add_argument('--setting', action='append', choices=['mutagenicity_node', 'mutagenicity_edge'],
                        help='repeat to select both settings (default: both)')
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('--workers must be positive')
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    plan, frozen = check_formal()
    code_hashes = dict(analysis_sha256=digest(response_gradient.__file__), replay_sha256=digest(__file__))
    for setting in dict.fromkeys(args.setting or plan['settings']):
        for seed in plan['seeds']:
            source = load_source(plan, frozen, setting, seed)
            for domain in plan['targets']:
                replay_unit(setting, seed, domain, plan, frozen, source, args.output.resolve(),
                            args.workers, code_hashes)


if __name__ == '__main__':
    main()
