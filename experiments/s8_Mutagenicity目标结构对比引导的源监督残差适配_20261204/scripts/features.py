"""Read authenticated label-free graph features and replay the frozen predictors."""
from dataclasses import dataclass
from importlib import import_module
from io import BytesIO
from pathlib import Path
import argparse

import numpy as np

from access import Archive
from common import ROOT, S2, S7_RUN, S2_PACKAGE, EXP, checked, load, publish, save, sha

DATASET = 'Mutagenicity'
GINE = 'gine_meanmax/source.pt'
WL = 'wl/wl_model.json'


class Inputs:
    """Collect the digests of the read-only dependencies actually used."""

    def __init__(self, archive):
        self.hashes = archive.pins().copy()

    def record(self, path, expected=None):
        digest = sha(path)
        if expected is not None and digest != expected:
            raise ValueError(f'Frozen digest mismatch at {path}')
        self.hashes[path.relative_to(ROOT).as_posix()] = digest
        return digest

    def read(self, path, expected):
        value = checked(path, expected)
        self.hashes[path.relative_to(ROOT).as_posix()] = expected
        return value


@dataclass(frozen=True)
class FeatureRows:
    ids: np.ndarray
    gine: np.ndarray
    wl: np.ndarray
    full_prehead_256: np.ndarray

    @property
    def last_layer_128(self):
        return self.full_prehead_256[:, 128:]

    def indices(self, ids):
        position = {gid: i for i, gid in enumerate(self.ids.tolist())}
        return np.asarray([position[gid] for gid in ids], dtype=np.int64)

    def save(self, path):
        stream = BytesIO()
        np.savez_compressed(stream, ids=self.ids, gine=self.gine, wl=self.wl,
                            full_prehead_256=self.full_prehead_256)
        publish(path, stream.getvalue())

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            return cls(**dict(data))


def model_paths(folder, split, seed, track):
    stem = folder / 'results/run-001/features' / split / str(seed) / track
    return stem.with_suffix('.npz'), stem.with_suffix('.json')


def source_manifest(archive, inputs, split, seed):
    name = f'mutagenicity_{split}/source/M1/seed{seed}/manifest.json'
    path = S2 / 'inputs' / name
    return path, inputs.read(path, archive.inputs['files'][name])


def raw_graphs(archive, inputs, split, seed, ids):
    """Return TU records with unmodified integer atom and bond IDs."""
    from cela import data

    path, manifest = source_manifest(archive, inputs, split, seed)
    plan = inputs.read(S2 / 'config.json', archive.s2['config_sha256'])
    raw = Path(plan['datasets'][DATASET]['raw_dir'])
    if manifest['dataset'] != DATASET:
        raise ValueError('Unexpected dataset')
    index_path = (path.parent / manifest['tu_index']).resolve()
    index = inputs.read(index_path, archive.s3['feature_index_sha256'])
    schema = data._schema(manifest, raw, DATASET)
    if not schema['has_node_types'] or not schema['typed_edges'] or schema['continuous_node_attributes']:
        raise ValueError('Expected original discrete Mutagenicity atom and bond attributes')
    inputs.record(Path(data.__file__))
    return data._raw_graphs(raw, DATASET, schema, ids, index)


def geometry_graphs(archive, inputs, split, case, seed, source_ids, target_ids):
    if (set(source_ids) - archive.allowed_source(split)
            or list(target_ids) != archive.expected(split, case, 'A')
            or (set(source_ids) | set(target_ids)).intersection(archive.expected(split, case, 'H'))):
        raise PermissionError('Invalid graph geometry roles')
    return raw_graphs(archive, inputs, split, seed, [*source_ids, *target_ids])


def load_models(archive, inputs, split, seed, track, roles):
    import torch

    if track == 'A':
        setting = f'mutagenicity_{split}'
        home = S2 / 'sources' / setting / f'P1-seed{seed}'
        source = inputs.read(home / 'SOURCE.json', archive.s2['sources'][f'{setting}/P1-seed{seed}'])
        files = source['files']
    elif track == 'B':
        home = S7_RUN / 'models' / split / str(seed) / 'B-models'
        files = {name: archive.s7_member(home / name) for name in (GINE, WL)}
    else:
        raise ValueError('Unknown track')
    for name in (GINE, WL):
        inputs.record(home / name, files[name])
    cp = torch.load(home / GINE, map_location='cpu', weights_only=True)
    if (cp['kind'], cp['version'], cp['method'], cp['readout']) != (
            'p1-gine-source', 1, 'gine_meanmax', 'mean_max_concat'):
        raise ValueError('Unexpected GINE checkpoint')
    settings = cp['settings']
    if (settings['hidden'], settings['backbone'], settings['seed']) != (64, 'pyg_gin_layernorm', seed):
        raise ValueError('Frozen GINE settings differ')
    if (cp['source_ids'] != list(map(str, roles['train'] + roles['val']))
            or cp['preprocessing']['fit_ids'] != roles['train']):
        raise ValueError('Frozen model source roles differ')
    if track == 'A' and cp['source_identity'] != source['identity']:
        raise ValueError('S2 checkpoint identity differs')
    wl_api = import_module(f'{S2_PACKAGE}.wl')
    inputs.record(Path(wl_api.__file__))
    for name in ('warmup.py', 'model.py'):
        inputs.record(ROOT / 'cela' / name)
    svm = wl_api.load_wl(home / 'wl')
    if cp['preprocessing'] != svm.preprocessing or cp['preprocessing']['class_values'] != [0, 1]:
        raise ValueError('Frozen GINE and WL input schemas differ')
    return cp, svm, wl_api.predict_wl


def embed(model, graphs, batch_size):
    """Pool two frozen GINE layers in exactly the SourceClassifier head order."""
    import torch
    from torch_geometric.data import Batch
    from torch_geometric.nn import global_max_pool, global_mean_pool

    pooled_chunks, scores = [], []
    with torch.inference_mode():
        for start in range(0, len(graphs), batch_size):
            chunk = graphs[start:start + batch_size]
            batch = Batch.from_data_list(chunk)
            x = batch.x.to(model.head.weight)
            edges = batch.edge_index.T
            degree = torch.bincount(edges.reshape(-1), minlength=len(x))
            layers = model.encoder.layer_nodes(x, degree, edges, batch.edge_type)
            full = torch.cat([pool(layer, batch.batch, size=batch.num_graphs)
                              for layer in layers for pool in (global_mean_pool, global_max_pool)], dim=1)
            logits = model.head(full)
            if full.shape != (len(chunk), 256) or not torch.equal(logits, model(chunk)):
                raise ValueError('Prehead pooling disagrees with frozen GINE forward')
            logp = logits.double().log_softmax(dim=1)
            scores.append((logp[:, 1] - logp[:, 0]).numpy())
            pooled_chunks.append(full.numpy())
    return np.concatenate(scores), np.concatenate(pooled_chunks)


def canonicalize(ids, gine, wl, saved_scores):
    archive_mask = np.asarray([str(i) in saved_scores for i in ids])
    archived_ids = np.asarray(ids)[archive_mask]
    errors = {}
    for name, key, score in (('gine', 's', gine), ('wl', 't', wl)):
        reference = np.asarray([saved_scores[str(i)][key] for i in archived_ids], dtype=np.float64)
        replayed = score[archive_mask]
        gap = float(np.max(np.abs(reference - replayed)))
        if (not np.isfinite(gap) or gap >= 5e-5
                or not np.array_equal(reference > 0, replayed > 0)):
            raise ValueError(f'Frozen {name} replay differs by {gap}')
        score[archive_mask] = reference
        errors[name] = gap
    return errors, len(archived_ids)


def replay(archive, split, seed, track, cases, plan):
    """Run the authenticated bfn4jet feature stage. No graph class-label API is used."""
    import torch
    from cela.data import _encode
    from cela.warmup import SourceClassifier, graph_data

    torch.set_num_threads(1)
    inputs = Inputs(archive)
    path, saved = archive.s7_model(track, split, seed)
    inputs.record(path, archive.s7_member(path))
    roles = saved['roles']
    _, historical = source_manifest(archive, inputs, split, seed)
    allowed = archive.allowed_source(split)
    if track == 'A':
        retained = allowed.intersection(roles['train'] + roles['val'])
        if (any(roles[role] != historical['roles'][role] for role in ('train', 'val'))
                or roles['cal'] != [i for i in roles['val'] if i in allowed]
                or retained != allowed):
            raise ValueError('Track A source roles differ')
    elif ({r: len(roles[r]) for r in ('train', 'val', 'cal')} != plan['roles']['track_b'][split]
            or set(roles['train'] + roles['val'] + roles['cal']) != allowed):
        raise ValueError('Track B source roles differ')
    if (set(roles['train']).intersection(roles['val']) or track == 'B'
            and set(roles['cal']).intersection(roles['train'] + roles['val'])):
        raise ValueError('Frozen source roles overlap')
    source_ids = [gid for role in ('train', 'val', 'cal') for gid in roles[role] if gid in allowed]
    target_ids = []
    for case in cases:
        for role in ('A', 'H'):
            expected = archive.expected(split, case, role)
            if roles['targets'][case][role] != expected or len(expected) != plan['roles'][
                    {'A': 'adaptation', 'H': 'evaluation'}[role]][case]:
                raise ValueError('Frozen target roles differ')
            target_ids.extend(expected)
    if (set(source_ids).intersection(target_ids)
            or any(str(i) not in saved['scores'] for i in [*roles['cal'], *target_ids])):
        raise ValueError('Invalid score replay roster')
    ids = list(dict.fromkeys(source_ids + target_ids))
    raw = raw_graphs(archive, inputs, split, seed, ids)
    cp, svm, predict_wl = load_models(archive, inputs, split, seed, track, roles)
    with torch.random.fork_rng(devices=[]):
        model = SourceClassifier(cp['preprocessing'], 64, cp['settings']['backbone'], cp['readout'])
    model.load_state_dict(cp['model'], strict=True)
    model.eval().requires_grad_(False)
    graphs = [_encode(gid, raw[gid], cp['preprocessing']) for gid in ids]
    gine, full = embed(model, [graph_data(g) for g in graphs], cp['settings']['batch_size'])
    logp = predict_wl(svm, graphs)
    wl = logp[:, 1] - logp[:, 0]
    if not all(np.isfinite(value).all() for value in (gine, wl, full)):
        raise ValueError('Nonfinite frozen model output')
    errors, n_replayed = canonicalize(ids, gine, wl, saved['scores'])
    return FeatureRows(np.asarray(ids), gine, wl, full), dict(
        track=track, split=split, seed=seed, cases=cases, assets=inputs.hashes,
        max_abs_error=errors, natural_actions_equal=True, head_forward_equal=True,
        n_replayed=n_replayed, n_computed_only=len(ids) - n_replayed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--split', required=True)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--track', required=True, choices=('A', 'B'))
    parser.add_argument('--case')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = load(EXP / 'configs/plan.json')
    cases = [args.case] if args.case else plan['splits'][args.split]
    rows, receipt = replay(Archive.open(), args.split, args.seed, args.track, cases, plan)
    path, receipt_path = model_paths(args.output, args.split, args.seed, args.track)
    rows.save(path)
    save(receipt_path, receipt)
    print(f'{args.track}/{args.split}/{args.seed} n={len(rows.ids)} '
          f'last_layer_128={rows.last_layer_128.shape} full_prehead_256={rows.full_prehead_256.shape} '
          f'head parity={receipt["head_forward_equal"]} n_replayed={receipt["n_replayed"]} '
          f'n_computed_only={receipt["n_computed_only"]} max_abs_error={receipt["max_abs_error"]}', flush=True)


if __name__ == '__main__':
    main()
