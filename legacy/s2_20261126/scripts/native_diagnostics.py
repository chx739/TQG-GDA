"""Frozen diagnostics for the strict native S2 protocol."""
import numpy as np


MODES = ('zero', 'structural_only', 'prior_only', 'prior_calibrated', 'v2_global')
PRIOR_MODES = ('prior_only', 'prior_calibrated')
SENSITIVITIES = ('order_sd', 'likelihood_weighted_log_probability', 'likelihood_weighted_probability')
STRUCTURE_SUCCESS = {'gradient_converged', 'relative_objective_converged', 'no_comparisons'}
PRIOR_SUCCESS = {'root_converged', 'root_at_float_resolution', 'gradient_converged', 'relative_objective_converged'}


def available_modes(fit, settings):
    diagnostics = fit['diagnostics']
    structure = diagnostics['structure']
    if structure['converged'] is not True or structure['status'] not in STRUCTURE_SUCCESS:
        raise ValueError('invalid structural solver outcome')
    structural = 'no_comparisons' if structure['status'] == 'no_comparisons' else 'fitted'
    expected = dict(zero='fitted', structural_only=structural, v2_global=structural)
    for mode in PRIOR_MODES:
        record = diagnostics[mode]
        solved = record['status'] in PRIOR_SUCCESS
        fallback = record['status'] == 'no_calibration_information'
        if record['converged'] is not solved or record['available'] is not (solved or fallback):
            raise ValueError(f'inconsistent prior solver outcome for {mode}')
        expected[mode] = 'no_calibration_information' if fallback else ('fitted' if solved else 'fit_failed')
    modes = tuple(mode for mode in MODES if expected[mode] != 'fit_failed')
    if diagnostics['mode_status'] != expected or set(fit['modes']) != set(modes):
        raise ValueError('inconsistent adaptation mode status')
    validate_structure_bootstrap(structure, fit['modes']['structural_only'], len(fit['ids']), settings)
    return modes


def validate_structure_bootstrap(structure, mode, graph_count, settings):
    if structure['graphs'] != graph_count or structure['orders'] != graph_count * settings.adapt_orders:
        raise ValueError('A graph or permutation count differs from registration')
    boot = structure['graph_bootstrap']
    n = settings.bootstrap_samples
    width = len(mode['eta'])
    valid = [i for i, eta in enumerate(boot['eta']) if eta is not None]
    if (n < 1 or boot['samples'] != n or boot['seed'] != settings.seed
            or any(len(boot[k]) != n for k in ('eta', 'component_ids', 'solver_status'))
            or boot['valid_samples'] != len(valid) or boot['failed_samples'] != n - len(valid)):
        raise ValueError('invalid A graph bootstrap count, seed or outcomes')
    if any((s in STRUCTURE_SUCCESS) != (eta is not None)
           for s, eta in zip(boot['solver_status'], boot['eta'], strict=True)):
        raise ValueError('inconsistent A graph bootstrap solver status')
    partitions = np.asarray(boot['component_ids'])
    if partitions.shape != (n, width) or partitions.dtype.kind not in 'iu':
        raise ValueError('invalid A graph bootstrap component IDs')
    support = np.asarray(boot['valid_component_support'])
    expected_support = np.zeros((width, width), dtype=int)
    for i in valid:
        expected_support += partitions[i, :, None] == partitions[i, None, :]
    if support.shape != (width, width) or not np.array_equal(support, expected_support):
        raise ValueError('invalid A graph bootstrap component support')
    samples = np.asarray([boot['eta'][i] for i in valid])
    if valid and (samples.shape != (len(valid), width)
                  or samples.dtype.kind not in 'fi' or not np.isfinite(samples).all()):
        raise ValueError('invalid A graph bootstrap eta')
    original = np.asarray(mode['components'])
    if (original.shape != (width,) or original.dtype.kind not in 'iu' or len(boot['eta_std']) != width
            or len(boot['eta_support_count']) != width
            or sorted(sorted(g) for g in structure['components']) != sorted(
                np.flatnonzero(original == i).tolist() for i in np.unique(original))):
        raise ValueError('invalid original A graph component membership')
    valid_partitions = partitions[valid]
    for token in range(width):
        group = original == original[token]
        shared = valid_partitions == valid_partitions[:, token, None]
        selected = np.all(shared == group, axis=1) & (np.count_nonzero(group) > 1)
        count = int(selected.sum())
        sd = boot['eta_std'][token]
        if boot['eta_support_count'][token] != count:
            raise ValueError('invalid A graph bootstrap eta support count')
        if count < 2:
            if sd is not None:
                raise ValueError('unsupported A graph bootstrap standard deviation')
        elif type(sd) not in (float, int) or sd < 0 or not np.isclose(sd, samples[selected,token].std(),
                                                                       rtol=1e-10, atol=1e-12):
            raise ValueError('invalid A graph bootstrap standard deviation')


def validate_sensitivity(record, modes, classes):
    if any(set(record.get(key, ())) != set(modes) for key in SENSITIVITIES):
        raise ValueError('incomplete H order sensitivity roster')
    for mode in modes:
        sd, logp, prob = (np.asarray(record[key][mode]) for key in SENSITIVITIES)
        if (any(a.shape != (classes,) or a.dtype.kind not in 'fi' or not np.isfinite(a).all()
                for a in (sd, logp, prob))
                or (sd < 0).any() or (sd > 0.5 + 1e-12).any()
                or (logp > 0).any() or abs(np.logaddexp.reduce(logp)) > 1e-8
                or (prob < 0).any() or (prob > 1).any()
                or not np.allclose(prob, np.exp(logp), rtol=1e-12, atol=np.nextafter(0., 1.))):
            raise ValueError(f'invalid H order sensitivity for {mode}')
