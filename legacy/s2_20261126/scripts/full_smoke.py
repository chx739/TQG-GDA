"""Build two small synthetic TU datasets and real domain-index files for the S2 acceptance run."""
import argparse
from pathlib import Path

import numpy as np

from cela.artifacts import digest, read_json, write_json
from .full_protocol import DEFAULT_CONFIG


def make_fixture(root):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=False)
    indices = root / 'idx'
    indices.mkdir()
    plan = read_json(DEFAULT_CONFIG)
    plan.update(profile='smoke', seeds=[3405], index_dir=str(indices), index_sha256={},
                gin_ce_epochs=2, score_bootstrap_samples=24)
    plan['cela'].update(hidden=8, epochs=2, batch_size=4, bootstrap_samples=3,
                        source_orders=1, adapt_orders=2, inference_orders=3)
    for name in plan['datasets']:
        typed = name == 'Mutagenicity'
        raw = root / name / 'raw'
        raw.mkdir(parents=True)
        rows = {key: [] for key in ['A', 'graph_labels', 'node_labels', 'graph_indicator']}
        if typed:
            rows['edge_labels'] = []
        sizes, counts = [], []
        offset = 1
        for gid in range(40):
            pair = gid // 2
            n = 4 + pair % 4
            edges = [(i, i + 1) for i in range(n - 1)]
            if pair % 3:
                edges.append((0, n - 1))
            if pair % 5 == 2:
                edges.append((0, 2))
            rows['graph_indicator'].extend([str(gid + 1)] * n)
            rows['node_labels'].extend(str((gid + j) % 3) for j in range(n))
            rows['graph_labels'].append(str((gid % 2) + (0 if typed else 1)))
            for a, b in edges:
                for i, j in [(a, b), (b, a)]:
                    rows['A'].append(f'{offset+i}, {offset+j}')
                    if typed:
                        rows['edge_labels'].append(str((a+b) % 2))
            offset += n
            sizes.append(n)
            counts.append(len(edges))
        for field, lines in rows.items():
            (raw / f'{name}_{field}.txt').write_text('\n'.join(lines) + '\n', encoding='ascii')
        plan['datasets'][name] = dict(raw_dir=str(raw), raw_sha256={p.name: digest(p) for p in sorted(raw.iterdir())})
        for prefix, values in [('idx', counts), ('node', sizes)]:
            order = np.argsort(-np.asarray(values), kind='stable')
            for domain, ids in enumerate(np.split(order, 4)):
                path = indices / f'{prefix}_{name}_{domain}.npy'
                np.save(path, ids.astype(np.int64))
                plan['index_sha256'][path.name] = digest(path)
    config = root / 'smoke.json'
    write_json(config, plan)
    return config


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    print(make_fixture(parser.parse_args().root))
