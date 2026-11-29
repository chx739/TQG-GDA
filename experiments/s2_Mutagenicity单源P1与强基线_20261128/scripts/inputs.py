"""Prepare P1 labels and label-blind A/H rosters, scoped to each independent setting."""
from pathlib import Path
from tempfile import TemporaryDirectory

from cela.artifacts import digest, read_json, write_json
from legacy.s2_20261126.scripts import fixed_inputs as fixed, full_inputs as tu

def prepare(run, plan):
    config = run/'config.json'
    if not (run/'inputs').exists():
        with TemporaryDirectory(dir=run, prefix='.prepare-') as tmp:
            directory = Path(tmp)/'inputs'
            spec = plan['datasets']['Mutagenicity']
            schema, sizes = tu._feature_index(directory, 'Mutagenicity', spec, typed=True)
            sources, targets = {}, {}
            for setting, s in plan['settings'].items():
                domains = tu._domains(config, plan, 'Mutagenicity', s['split'], sizes[s['split']])
                write_json(directory/setting/'domains.json', domains)
                sources[setting] = domains[str(plan['source'])]
                for target in plan['targets']:
                    roles = fixed._target_roles(domains[str(target)], setting, target, plan['target_split'],
                                                plan['target_holdout_fraction'])
                    path = directory/fixed._target_manifest(setting, target)
                    manifest = tu._graph_manifest(path, schema, directory)
                    write_json(path, manifest | dict(setting=setting, target=target, roles=roles))
                    targets[setting,target] = roles['H']
            filename = 'Mutagenicity_graph_labels.txt'
            metadata = tu._label_metadata(tu._raw_path(spec, filename), spec['raw_sha256'][filename],
                                         len(sizes['node']), [*sources.values(), *targets.values()])
            for (setting,target), ids in targets.items():
                path = fixed._target_manifest(setting,target).with_name('evaluation-offsets.json')
                write_json(directory/path, fixed._scoped_metadata(metadata, ids))
            for setting, ids in sources.items():
                fixed._prepare_source((directory,setting,plan['source'],ids,spec,schema,
                    fixed._scoped_metadata(metadata, ids),plan['seeds'],plan['source_split'],plan['source_train_fraction']))
            files = {str(p.relative_to(directory)):digest(p) for p in directory.rglob('*.json')}
            write_json(directory/'inputs.json', dict(version=1, config_sha256=digest(config), protocol_sha256=digest(run/'protocol.json'),
                       split={k:plan[k] for k in fixed.SPLIT_FIELDS}, files=files))
            directory.rename(run/'inputs')
    return verify(run, plan)

def verify(run, plan):
    config = run/'config.json'
    receipt = tu.verify_inputs(run,config)
    if receipt.get('protocol_sha256') != digest(run/'protocol.json'):
        raise PermissionError('Prepared inputs belong to another run')
    fixed._check_split(receipt,plan)
    held_out = []
    for setting in plan['settings']:
        for seed in plan['seeds']:
            cfg = source(run, plan, setting, seed, labels=False)
            roles = read_json(cfg['data']['manifest'])['roles']
            if plan['profile'] == 'formal' and (len(roles['train']), len(roles['val'])) != (867,217):
                raise ValueError('Formal P1 source coverage differs from the plan')
        for target in plan['targets']:
            roles, ids = fixed._checked_roles(run/'inputs',receipt,setting,target)
            fixed._check_original_domain(config,plan,setting,target,ids)
            held_out.extend(roles['H'])
            if plan['profile'] == 'formal' and (len(roles['A']),len(roles['H'])) != (759,325 + (target == 3)):
                raise ValueError('Formal target split sizes differ from registration')
            path = fixed._target_manifest(setting,target).with_name('evaluation-offsets.json')
            meta = read_json(tu._member(run/'inputs',receipt,path))
            if (set(meta['scope_sha256']) != {tu._scope_key(roles['H'])} or
                    {i for i,o in enumerate(meta['offsets']) if o is not None} != set(roles['H'])):
                raise PermissionError('Invalid H label scope')
    if plan['profile'] == 'formal' and (len(held_out),len(set(held_out))) != (1952,1683):
        raise ValueError('Formal H graph coverage differs from registration')
    return receipt

def source(run, plan, setting, seed, *, labels):
    if setting not in plan['settings'] or seed not in plan['seeds']:
        raise ValueError('Unknown source unit')
    cfg = fixed.source_config(run,run/'config.json',setting,plan['source'],seed,source_labels=labels)
    cfg['gin_ce_epochs'] = plan['gin_ce_epochs']
    return cfg

def target(run, plan, setting, domain):
    if setting not in plan['settings'] or domain not in plan['targets']:
        raise ValueError('Unknown target')
    return fixed.target_config(run,run/'config.json',setting,domain)

def held_labels(run, plan, setting, domain, freeze_sha):
    # Scoring-only capability; reconstruct and authenticate the *entire* freeze before decoding labels.
    from .scoring import granted_freeze
    frozen = granted_freeze(run, plan, freeze_sha)
    key = f'{setting}/t{domain}'
    cfg = target(run,plan,setting,domain)
    roles = read_json(cfg['data']['manifest'])['roles']
    if roles['H'] != frozen['H'][key] or roles['A'] != frozen['A'][key]:
        raise PermissionError('Held-out roles differ from global prediction seal')
    spec = plan['datasets']['Mutagenicity']
    directory, receipt = tu._receipt(run,run/'config.json')
    meta = read_json(tu._member(directory,receipt,fixed._target_manifest(setting,domain).with_name('evaluation-offsets.json')))
    filename = 'Mutagenicity_graph_labels.txt'
    ids = roles['H']
    values = tu._read_selected(meta,tu._raw_path(spec,filename),spec['raw_sha256'][filename],ids,ids)
    return [frozen['class_values'][setting].index(values[i]) for i in ids]
