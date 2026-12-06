"""Blind phase completeness and deterministic SHA-256 receipts."""
import hashlib

import numpy as np

from s8c_extract import blocks, feature_path
from s8c_io import EXP, REFERENCE, ROOT, ROLES, S8, check, encode, load, max_error, save, sha
from s8c_probes import fusion, key_for, threshold


def code_digests(folder):
    paths = [folder / name for name in ('README.md','EXPERIMENT_DESIGN.md','.gitignore','run.sh','configs/plan.json')]
    paths.extend(p for section in ('scripts','tests') for p in (folder/section).glob('*.py'))
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(paths)}


def test_receipt(folder, passed):
    return dict(status='passed', tests=passed, code_sha256=hashlib.sha256(encode(code_digests(folder))).hexdigest())


def member_digests(folder, paths):
    files = {}
    for p in paths:
        if p.is_symlink() or not p.is_file():
            raise PermissionError(f'Missing regular artifact {p}')
        files[p.relative_to(folder).as_posix()] = sha(p)
    return files


def bind(path, obj, verify):
    if verify:
        if path.is_symlink() or not path.is_file() or path.read_bytes() != encode(obj):
            raise PermissionError(f'Changed or incomplete {path.name}')
    else:
        save(path, obj)
    return sha(path)


def blind_files(folder, plan):
    paths = [folder / 'unit_tests.log']
    paths.extend(folder/'results'/name for name in ('wl.npz','wl_receipt.json','blind_predictions.npz','blind_artifacts.json'))
    for model in plan['backbones']:
        paths.extend(feature_path(folder, model, role) for role in (None, *ROLES))
    return paths


def extraction_scores(folder, assets, plan, meta):
    """Revalidate the blinded feature rosters and replay evidence before unblinding."""
    wl_receipt = load(folder/'results/wl_receipt.json')
    if (wl_receipt != meta['wl_receipt'] or set(wl_receipt['errors']) != set(REFERENCE)
            or set(wl_receipt['support']) != set(ROLES)):
        raise PermissionError('Missing WL replay evidence')
    tol = plan['tolerances']
    with np.load(folder/'results/wl.npz', allow_pickle=False) as raw:
        if set(raw.files) != {f'{role}__{field}' for role in ROLES for field in ('ids','sizes','score')}:
            raise PermissionError('Unexpected WL archive schema')
        sizes, wl = {}, {}
        for role in ROLES:
            ids = assets.roles[role]
            sizes[role], wl[role] = (raw[f'{role}__{k}'] for k in ('sizes','score'))
            indices = raw[f'{role}__ids']
            if (not np.issubdtype(indices.dtype, np.integer) or indices.tolist() != ids
                    or sizes[role].shape != (len(ids), 2) or not np.issubdtype(sizes[role].dtype,np.integer)
                    or wl[role].shape != (len(ids),) or not np.isfinite(wl[role]).all()
                    or np.any(sizes[role][:,0] < 1) or np.any(sizes[role][:,1] < 0)
                    or set(wl_receipt['support'][role]) != {str(i) for i in range(plan['wl']['height']+1)}):
                raise PermissionError('WL roster or shape differs')
            for support in wl_receipt['support'][role].values():
                fractions = [support[k] for k in ('unseen_token_fraction','unseen_l2_energy_fraction_mean',
                                                  'unseen_l2_energy_fraction_median')]
                colors = [support[k] for k in ('seen_unique_colors_per_graph','unseen_unique_colors_per_graph')]
                if (not all(0 <= v <= 1 for v in fractions)
                        or not all(np.isfinite(v) and v >= 0 for v in colors)):
                    raise PermissionError('Invalid WL support statistics')
            if role in REFERENCE and (not 0 <= wl_receipt['errors'][role] < tol['wl'] or not np.array_equal(
                    wl[role], assets.predictions['wl']['scores'][role]['score'])):
                raise PermissionError('WL frozen replay differs')
    gine_scores = {}
    for model in plan['backbones']:
        receipt = load(feature_path(folder, model))
        if receipt['model'] != model or set(receipt['roles']) != set(ROLES):
            raise PermissionError('Missing GINE replay evidence')
        gine_scores[model] = {}
        for role, evidence in receipt['roles'].items():
            with np.load(feature_path(folder, model, role), allow_pickle=False) as f:
                ids = assets.roles[role]
                valid_fields = {'ids','full','w','bias','native_score','score','terms','mean','max',
                                'sum','logsumexp','q90','std'}
                if (set(f.files) != valid_fields or not np.issubdtype(f['ids'].dtype,np.integer)
                        or f['ids'].tolist() != ids
                        or evidence['n'] != int(sizes[role][:,0].sum())
                        or evidence['covariance_trace'] < 0 or len(evidence['node_mean']) != 128
                        or not np.isfinite(evidence['node_mean']).all()):
                    raise PermissionError('GINE roster or node-statistic evidence differs')
                shapes = dict(full=(len(ids),512), w=(512,), bias=(),native_score=(len(ids),),
                              score=(len(ids),),terms=(len(ids),4))
                shapes.update({key:(len(ids),128) for key in ('mean','max','sum','logsumexp','q90','std')})
                measures = {key:f[key] for key in shapes}
                if any(v.shape != shapes[k] or not np.isfinite(v).all() for k,v in measures.items()):
                    raise PermissionError('Invalid extracted GINE arrays')
                terms, logit = blocks(measures['full'], measures['w'], measures['bias'])
                if not np.array_equal(terms, measures['terms']):
                    raise PermissionError('Frozen head blocks differ from cached features')
                head = max_error('sealed GINE head', logit, measures['native_score'], tol['head'])
                mean_max = max_error('sealed mean_max', np.column_stack((measures['mean'], measures['max'])),
                                     measures['full'][:,-256:], tol['mean_max'])
                errors = dict(head=head, mean_max=mean_max)
                expected = measures['native_score']
                if role in REFERENCE:
                    expected = assets.predictions[model]['scores'][role]['score']
                    errors['replay'] = max_error('sealed GINE score', measures['native_score'], expected, tol['gine'])
                if (errors != evidence['errors'] or errors != meta['models'][model]['replay'][role]
                        or not np.array_equal(measures['score'], expected)):
                    raise PermissionError('GINE frozen replay evidence differs')
                gine_scores[model][role] = measures['score']
    return gine_scores, wl


def validate_blind(folder, assets, plan):
    meta = load(folder/'results/blind_artifacts.json')
    if meta['roles'] != assets.roles or set(meta['models']) != set(plan['backbones']):
        raise PermissionError('Blind roster or backbone grid differs from S6')
    pi = float(assets.source['train'].mean())
    if meta['source_prior'] != pi:
        raise PermissionError('Source threshold prior differs')
    gine, wl = extraction_scores(folder, assets, plan, meta)
    expected = set()
    with np.load(folder/'results/blind_predictions.npz', allow_pickle=False) as predictions:
        for model, value in meta['models'].items():
            if set(value['rows']) != set(REFERENCE) or set(value['pooling']) != set(plan['pooling']):
                raise PermissionError('Incomplete blind result grid')
            baseline = {'gine_raw','wl_raw','fixed_fusion_rank','fixed_fusion_cal'}
            pools = {f'pool_{pool}_{rho}_{mode}' for pool in plan['pooling']
                     for rho in ('auc','nll') for mode in ('single','fusion')}
            align = {f'gine_{kind}{mode}' for kind in ('center','zscore','coral','block_zscore')
                     for mode in ('','_wl_fusion')} | {'gine_raw_wl_fusion','gine_em_raw','gine_em_temp','fusion_em'}
            for role, item in value['rows'].items():
                ref = REFERENCE[role]
                methods = baseline | pools | (align if role != 'val' else set())
                if set(item['methods']) != methods:
                    raise PermissionError('Blind methods differ from the registered matrix')
                for method, config in item['methods'].items():
                    key = key_for(model, role, method)
                    ref_key = f'{key}__reference'
                    expected.update((key, ref_key))
                    held, reference = predictions[key], predictions[ref_key]
                    is_logit = method not in ('wl_raw','fixed_fusion_rank') and not method.endswith('_wl_fusion')
                    if (held.shape != (len(assets.roles[role]),) or reference.shape != (len(assets.roles[ref]),)
                            or not np.isfinite(held).all() or not np.isfinite(reference).all()
                            or config['reference_role'] != ref or config['threshold'] != threshold(reference, pi)
                            or config['log_odds'] is not is_logit):
                        raise PermissionError('Blind score or reference threshold differs')
                g, w = gine[model], wl
                ranked = {r: fusion(g[r], w[r], g[ref], w[ref]) for r in (role,ref)}
                scale = value['base_calibration']
                if not np.isfinite([scale['alpha'],scale['beta']]).all() or scale['alpha'] <= 0.:
                    raise PermissionError('Invalid fusion calibration receipt')
                calibrated = {r: scale['alpha']*s + scale['beta'] for r,s in ranked.items()}
                for method, vector in (('gine_raw',g),('wl_raw',w),('fixed_fusion_rank',ranked),
                                       ('fixed_fusion_cal',calibrated)):
                    key = key_for(model,role,method)
                    if (not np.array_equal(predictions[key], vector[role]) or
                            not np.array_equal(predictions[f'{key}__reference'], vector[ref])):
                        raise PermissionError('Blind baseline or its reference scores differ from the replay')
        if set(predictions.files) != expected:
            raise PermissionError('Unexpected blind predictions')
    test = load(folder/'unit_tests.log')
    if (type(test['tests']) is not int or test['tests'] < 1 or test != test_receipt(folder, test['tests'])):
        raise PermissionError('Testing evidence is missing or stale')


def blind_seal(folder, plan, assets, *, verify=False):
    path = folder/'blind_manifest.json'
    if verify and not path.is_file():
        raise PermissionError('Missing blind manifest')
    try:
        files = member_digests(folder, blind_files(folder, plan))
        code = code_digests(folder)
        if load(folder/'configs/plan.json') != plan:
            raise ValueError('Plan changed')
        if verify:
            for path_name, h in assets.digest_map.items():
                check(ROOT/path_name, h)
        dep = {str(p.relative_to(ROOT)): sha(p) for p in (
            S8/'scripts/common.py', S8/'scripts/residual.py',
            next(EXP.parent.glob('s7_*/scripts/ranking.py')))}
        payload = dict(schema=1, s6=plan['s6'], assets=assets.digest_map, code=code,
                       dependencies=dep, files=files, raw_label_sha256=assets.raw_label_sha)
        if verify:
            token = bind(path, payload, verify=True)
            validate_blind(folder, assets, plan)
            return token
        validate_blind(folder, assets, plan)
        return bind(path, payload, verify=False)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise PermissionError(f'Blind manifest validation failed: {exc}') from exc


def diagnostic_seal(folder, plan, blind, *, verify=False):
    paths = [folder/'results'/f'{name}_diagnostic.json' for name in plan['backbones']]
    paths.extend(folder/name for name in ('results_summary.json','results_aggregate.json','REPORT.md'))
    return bind(folder/'diagnostic_manifest.json',
                dict(schema=1, blind_sha256=blind, files=member_digests(folder, paths)), verify)
