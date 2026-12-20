"""Observations only. No diagnostic is used to select features, models or updates."""
import math

import numpy as np

from config import require


def architecture(net):
    import torch
    if net is None:
        return []
    return [[m.in_features, m.out_features] for layer in net.layers
            for m in layer if isinstance(m, torch.nn.Linear)]


def inputs(graphs, sizes, stats):
    a = np.vstack([g.attrs for g in graphs])
    x, e = (np.concatenate([getattr(g, key) for g in graphs]) for key in ('nodes', 'types'))
    return dict(input_table_rows=list(sizes), graphs=len(graphs), nodes=len(x), edges=len(e),
                missing_rate=dict(continuous=float(np.mean(a[:, 1] == 0)), edge_type=float(np.mean(a[:, 2] == 0))),
                oov_rate=dict(node=float(np.mean(x == 0)), edge=float(np.mean(e == 0)) if len(e) else 0.),
                nonzero_attribute_columns=np.any(a != 0., axis=0).tolist(),
                kernel_views=stats)


class Usage:
    """Count scalar parameters with a nonzero pre-clip data/objective gradient on any step."""
    def __init__(self, parameters):
        import torch
        self.params = list(parameters)
        self.used = [torch.zeros_like(p, dtype=torch.bool) for p in self.params]

    def observe(self):
        for p, mask in zip(self.params, self.used):
            if p.grad is not None:
                mask.logical_or_(p.grad != 0.)

    def check(self):
        import torch
        require(bool(torch.stack([p.detach().isfinite().all() for p in self.params]).all()), 'nonfinite parameters')

    def stats(self, net):
        import torch
        self.check()
        total = sum(p.numel() for p in self.params)
        padding = 0 if net is None else net.node.embedding_dim + net.edge.embedding_dim
        active = int(torch.stack([x.sum() for x in self.used]).sum().item())
        require(active <= total - padding, 'padding gradient')
        return dict(backbone_shape=architecture(net), gating='none', parameters=total,
                    non_padding_parameters=total - padding, effective_parameters=active)


def rate(x):
    return type(x) in (int, float) and 0 <= x <= 1


def validate_inputs(row, reference=None, count=None):
    fields = {'input_table_rows', 'graphs', 'nodes', 'edges', 'missing_rate', 'oov_rate',
              'nonzero_attribute_columns', 'kernel_views'}
    require(isinstance(row, dict) and fields <= row.keys(), 'missing fit inputs')
    n, nodes, edges = (row[k] for k in ('graphs', 'nodes', 'edges'))
    require(all(type(x) is int for x in (n, nodes, edges)) and nodes >= n > 0 and edges >= 0
            and (count is None or n == count), 'wrong graph count')
    sizes = row['input_table_rows']
    require(len(sizes) == 2 and all(type(x) is int and x > 0 for x in sizes), 'embedding rows')
    for key, names in [('oov_rate', {'node', 'edge'}), ('missing_rate', {'continuous', 'edge_type'})]:
        require(set(row[key]) == names and all(map(rate, row[key].values())), 'invalid input rates')
    mask = row['nonzero_attribute_columns']
    require(len(mask) == 9 and all(type(x) is bool for x in mask), 'attribute columns')
    views = row['kernel_views']
    require(isinstance(views, dict) and set(views) == {'n_graphs', 'f_columns', 'p_columns', 'h_columns',
                                                     'f_nnz', 'p_nnz', 'h_nnz'}
            and all(type(x) is int and x >= 0 for x in views.values()), 'invalid kernel views')
    require(views['n_graphs'] == n and views['h_columns'] == 45 and views['h_nnz'] <= n * 45
            and views['f_columns'] == views['p_columns'] > 0
            and views['f_nnz'] == views['p_nnz'] <= min(5 * nodes, n * views['f_columns'])
            and (views['f_nnz'] == 0) == (row['oov_rate']['node'] == 1.), 'inconsistent kernel views')
    if reference is not None:
        require(sizes == reference['input_table_rows']
                and views['f_columns'] == reference['kernel_views']['f_columns'], 'query vocabulary mismatch')


def validate_fit(row, key, expected_id):
    from config import DEPTH, DIM, FOLDS, FROZEN, STEPS, STUDENT_WIDTH, WIDTH
    required = {'role', 'fit_id', 'backbone_shape', 'input_table_rows', 'missing_rate', 'oov_rate',
                'kernel_views', 'map_source', 'task_gradient_enabled', 'bound_hit_rate',
                'gating', 'parameters', 'non_padding_parameters', 'effective_parameters'}
    require(isinstance(row, dict) and required <= row.keys() and row['gating'] == 'none', 'missing fit diagnostics')
    require(row['role'] == ('source' if key == 'source' else 'adapt')
            and row['fit_id'] == expected_id and isinstance(expected_id, str)
            and len(expected_id.split('/')) == 4
            and expected_id.split('/')[1].startswith(row['role'] + '_s')
            and expected_id.split('/')[-1] in ([f'fold{k}' for k in range(FOLDS)] if key == 'source' else [key]),
            'wrong fit identity')
    total, nonpad, effective = (row[k] for k in ('parameters', 'non_padding_parameters', 'effective_parameters'))
    require(all(type(x) is int for x in (total, nonpad, effective))
            and 0 <= effective <= nonpad <= total, 'parameter inventory')
    base = [[WIDTH, WIDTH]] * (2 * DEPTH)
    if key in FROZEN:
        shape, mapping = [base] * FOLDS, 'none'
        folds = row.get('folds', [])
        require(len(folds) == FOLDS and total == 0 and row.get('shared_replay') == ['gine', 'kernel'],
                'incomplete frozen replay')
        for fold in folds:
            validate_inputs(fold, count=folds[0]['graphs'])
        for field in ('backbone_shape', 'input_table_rows', 'missing_rate', 'oov_rate', 'kernel_views'):
            require(row[field] == [fold[field] for fold in folds], 'inconsistent replay views')
    elif key == 'source':
        shape, mapping = base, 'none'
        validate_inputs(row)
        validate_inputs(row.get('held_out'), reference=row)
        require(row['held_out'].get('backbone_shape') == base and row.get('train_graphs') == row['graphs']
                and row.get('tokens') == row['kernel_views']['f_columns']
                and total - nonpad == 2 * WIDTH, 'source fold mismatch')
    else:
        direct = key == 'direct_view'
        shape = [] if direct else [[STUDENT_WIDTH, STUDENT_WIDTH]] * (2 * DEPTH)
        mapping = 'none' if direct else ('source' if key in ('source_map', 'ordinary_aux') else 'target')
        validate_inputs(row)
        validate_inputs(row.get('target'), reference=row)
        require(row.get('steps') == STEPS and (total == nonpad == DIM if direct else
                total - nonpad == 2 * STUDENT_WIDTH), 'student inventory')
        samples = row.get('task_gradient_samples')
        require(isinstance(samples, list) and len(samples) == 2, 'missing gradient samples')
        for i, sample in enumerate(samples):
            require(isinstance(sample, dict) and set(sample) == {'connected', 'norm'}
                    and sample['connected'] is row['task_gradient_enabled']
                    and type(sample['norm']) in (int, float) and math.isfinite(sample['norm'])
                    and sample['norm'] >= 0 and ((i and sample['connected']) or sample['norm'] == 0),
                    'invalid gradient sample')
        require(row.get('bounded') is (key != 'free_update'), 'wrong bound flag')
    if key != 'source':
        consumed = {'gine': ['gine'], 'kernel': ['kernel'], 'direct_view': ['kernel']}.get(key, ['gine', 'kernel'])
        require(row.get('consumed_views') == consumed and row.get('views') == len(consumed), 'wrong views')
    require(row['backbone_shape'] == shape and row['map_source'] == mapping, 'backbone or map drift')
    require(row['task_gradient_enabled'] is (mapping == 'target' and key != 'stop_task'), 'task path drift')
    require(rate(row['bound_hit_rate']) if row.get('bounded') else row['bound_hit_rate'] is None,
            'invalid bound rate')
