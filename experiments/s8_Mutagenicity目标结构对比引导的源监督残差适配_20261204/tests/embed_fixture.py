"""Generate synthetic TU records and frozen GINE embeddings under bfn4jet."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from common import save
from features import FeatureRows, embed

import torch
from cela import data
from cela.warmup import SourceClassifier, graph_data


def main(folder):
    torch.set_num_threads(1)
    torch.manual_seed(8161)
    name = 'Toy'
    ids = list(range(28))
    manifest = folder / 'toy.json'
    settings = dict(dataset=name, manifest=str(manifest), raw_dir=str(folder))
    config = dict(dataset=name, typed_edges=True, node_type_provenance='synthetic atom categories',
                  roles={'all': ids})
    save(manifest, config)
    rows = {k: [] for k in ('graph_indicator', 'A', 'node_labels', 'edge_labels')}
    offset = 0
    for gid in ids:
        n = 2 + gid % 3
        rows['graph_indicator'].extend([gid + 1] * n)
        rows['node_labels'].extend((gid + j * 7) % 14 for j in range(n))
        for j in range(n - 1):
            start, end = offset + j + 1, offset + j + 2
            rows['A'].extend([f'{start}, {end}', f'{end}, {start}'])
            rows['edge_labels'].extend([(gid + j) % 3] * 2)
        offset += n
    for name_suffix, values in rows.items():
        (folder / f'Toy_{name_suffix}.txt').write_text('\n'.join(map(str, values)) + '\n')
    index = folder / 'tu-index.json'
    data.build_tu_index(settings, index)
    schema = data._schema(config, folder, name)
    raw = data._raw_graphs(folder, name, schema, ids, data._json(index))
    assert {int(i) for row in raw.values() for i in row[0]} == set(range(14))
    assert {int(i) for row in raw.values() for i in row[2]} == set(range(3))
    assert all(len(set(map(tuple, row[1]))) == len(row[2]) for row in raw.values())
    pre = data._fit(raw, ids, [int(gid % 2) for gid in ids], schema, name)
    assert len(pre['common_types']) == 4
    graph_inputs = [graph_data(data._encode(gid, raw[gid], pre)) for gid in ids]
    model = SourceClassifier(pre, 64, 'pyg_gin_layernorm', 'mean_max_concat').eval()
    score, full = embed(model, graph_inputs, 5)
    model.head.bias.data[1] -= float(np.median(score))
    score, full = embed(model, graph_inputs, 5)
    wl = np.cos(np.asarray(ids) + .5)
    FeatureRows(np.asarray(ids), score, wl, full).save(folder / 'features.npz')
    save(folder / 'raw.json', raw)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
