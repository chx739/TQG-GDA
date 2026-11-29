"""Generate one artificial marked-graph TU dataset for the fixed A/H smoke run."""
import argparse
from pathlib import Path

import numpy as np

from cela.artifacts import digest, read_json, write_json
from .fixed_protocol import DEFAULT_CONFIG


def make_fixture(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    raw = root / 'Mutagenicity' / 'raw'
    raw.mkdir(parents=True)
    index = root / 'idx'
    index.mkdir()
    plan = read_json(DEFAULT_CONFIG)
    plan.update(profile='smoke', seeds=[3405], index_dir=str(index), index_sha256={},
                gin_ce_epochs=2, score_bootstrap_samples=24)
    plan['cela'].update(epochs=2, hidden=8, batch_size=8, source_orders=1, adapt_orders=2,
                        inference_orders=3, bootstrap_samples=3)
    rows = {key: [] for key in ['A', 'graph_labels', 'node_labels', 'graph_indicator', 'edge_labels']}
    sizes, counts = [], []
    offset = 1
    for gid in range(112):
        pair = gid // 2
        n = 4 + pair % 4
        edges = [(i, i+1) for i in range(n-1)]
        if pair % 3:
            edges.append((0, n-1))
        if pair % 5 == 2:
            edges.append((0, 2))
        rows['graph_indicator'].extend([str(gid+1)] * n)
        rows['node_labels'].extend(str((gid+i) % 3) for i in range(n))
        rows['graph_labels'].append(str(gid % 2))
        for i, j in edges:
            for a, b in [(i, j), (j, i)]:
                rows['A'].append(f'{offset+a}, {offset+b}')
                rows['edge_labels'].append(str((a+b) % 2))
        offset += n
        sizes.append(n)
        counts.append(len(edges))
    for key, values in rows.items():
        (raw / f'Mutagenicity_{key}.txt').write_text('\n'.join(values) + '\n', encoding='ascii')
    plan['datasets']['Mutagenicity'] = dict(raw_dir=str(raw), raw_sha256={p.name:digest(p) for p in raw.iterdir()})
    for prefix, sort_key in [('node', sizes), ('idx', counts)]:
        order = np.argsort(-np.array(sort_key), kind='stable')
        for domain, ids in enumerate(np.split(order, 4)):
            path = index / f'{prefix}_Mutagenicity_{domain}.npy'
            np.save(path, ids.astype(np.int64))
            plan['index_sha256'][path.name] = digest(path)
    path = root / 'smoke.json'
    write_json(path, plan)
    return path


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(make_fixture(parser.parse_args().root))
