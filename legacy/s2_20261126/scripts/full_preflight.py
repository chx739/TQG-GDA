"""Check registered real source vocabularies and measure exact inference on each largest graph."""
import argparse
from pathlib import Path
import resource
from tempfile import TemporaryDirectory
from time import monotonic

import numpy as np
import torch

from cela import pipeline
from cela.artifacts import read_json, write_json
from cela.data import load_task
from . import full_inputs, full_protocol


@torch.no_grad()
def exercise(graph, pre, cfg, workspace):
    torch.manual_seed(cfg.seed)
    model = pipeline.make_model(pre, cfg).eval()
    path = Path(workspace) / 'trace.pt'
    timings, storage = {}, {}
    for phase, count in [('adapt', cfg.adapt_orders), ('predict', cfg.inference_orders)]:
        start = monotonic()
        traces = [model.trace(graph, o) for o in pipeline.orders(graph, cfg.seed, phase, count)]
        out, _, _ = pipeline.ensemble(traces, None, None, 0.)
        if not out.isfinite().all() or not torch.allclose(out.exp().sum(), out.new_tensor(1.)):
            raise ValueError('Maximum graph did not produce a valid probability vector')
        torch.save([vars(t) for t in traces], path)
        storage[phase] = path.stat().st_size
        path.unlink()
        timings[phase] = monotonic() - start
        del traces
    return dict(graph_id=graph.id, nodes=len(graph.x), edges=len(graph.edges), seconds=timings,
                serialized_trace_bytes=storage, process_peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def preflight(config, workspace, output):
    workspace = Path(workspace)
    full_protocol.register(workspace, config)
    full_inputs.prepare(workspace, config)
    full_inputs.verify_inputs(workspace, config)
    plan = read_json(config)
    audits, largest = [], {}
    for setting, spec in plan['settings'].items():
        ds = spec['dataset']
        raw_dir = Path(plan['datasets'][ds]['raw_dir'])
        labels_path = raw_dir / f'{ds}_edge_labels.txt'
        marks = set(np.loadtxt(labels_path, dtype=np.int64, ndmin=1).tolist()) if spec['typed'] else {0}
        domain_ids = [set(full_inputs.target_ids(workspace, setting, t)) for t in plan['domains']]
        node_ids = np.loadtxt(raw_dir / f'{ds}_graph_indicator.txt', dtype=np.int64) - 1
        largest_id = int(np.bincount(node_ids).argmax())
        target_domain = next(t for t, ids in enumerate(domain_ids) if largest_id in ids)
        for source in plan['domains']:
            for seed in plan['seeds']:
                data_cfg = full_inputs.source_config(workspace, config, setting, source, seed)
                data = load_task(data_cfg, roles=('train', 'val'))
                pre = data.preprocessing
                if set(pre['edge_values']) != marks or any(len(set(t.tolist())) != 2 for t in data.labels.values()):
                    raise ValueError(f'Missing source edge marks or classes: {setting}/{source}/{seed}')
                audits.append(dict(setting=setting, source=source, seed=seed, train=len(data.graphs['train']),
                                   validation=len(data.graphs['val']), edge_marks=pre['edge_values']))
                if ds not in largest and source != target_domain:
                    cfg = full_inputs.target_config(workspace, config, setting, target_domain, 0)
                    manifest = read_json(cfg['data']['manifest'])
                    role = 'H' if largest_id in manifest['roles']['H'] else 'A'
                    source_ids = [g.id for group in data.graphs.values() for g in group]
                    graphs = load_task(cfg, roles=(role,), preprocessing=pre,
                                       checkpoint_source_ids=source_ids).graphs[role]
                    graph = next(g for g in graphs if int(g.id) == largest_id)
                    opts = pipeline.Settings(seed=seed, **plan['cela'])
                    with TemporaryDirectory(dir=workspace) as tmp:
                        largest[ds] = exercise(graph, pre, opts, tmp)
                    print('LARGEST', ds, largest[ds], flush=True)
    write_json(output, dict(source_roles=audits, largest_graph_probes=largest,
                            source_weights='random initialization for engineering acceptance only'))
    print('CHECKED SOURCE UNITS', len(audits), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=full_protocol.DEFAULT_CONFIG)
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    preflight(args.config.resolve(), args.workspace.resolve(), args.output.resolve())
