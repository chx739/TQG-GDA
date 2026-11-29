from contextlib import redirect_stdout
from io import StringIO
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch

from cela.artifacts import digest, read_json, write_json
from cela.model import Trace
from experiments.s2_Mutagenicity单源P1与强基线_20261128.scripts import protocol as p1, smoke_fixture, units
from experiments.s3_共享结构偏移与源损失诊断_20261129.scripts import source_ablation as s3
from experiments.s4a_Mutagenicity单源P1损失权重五种子复验_20261129.scripts import source
from legacy.s2_20261126.scripts import fixed_inputs, full_inputs


class SourceStructureTests(unittest.TestCase):
    def test_individual_edge_mass_observed_group_and_true_class(self):
        # The observed token bundles mass 2, the observed edge has mass 1.
        # Another class-weighted group contributes mass 4 * exp(a) to the edge denominator.
        trace = Trace(torch.zeros(2), torch.tensor([[[2., 3.], [4., 0.]]], dtype=torch.float64).log(),
                      torch.tensor([[[0., 0.], [0., math.log(2.)]]], dtype=torch.float64),
                      torch.tensor([0]), torch.tensor([0]), torch.tensor([0.], dtype=torch.float64))
        for label, total in [(0, 9.), (1, 13.)]:
            edge, token = source.step_losses(trace, label)
            self.assertAlmostEqual(edge.item(), math.log(total))
            self.assertAlmostEqual(token.item(), math.log(5. / 2.))
        trace.log_w[0, 0, 1] = -torch.inf
        self.assertEqual(source.step_losses(trace, 0)[1].item(), 0.)
        trace.true_u.fill_(100.)
        with self.assertRaises(ArithmeticError):
            source.step_losses(trace, 0)

    def test_empty_graph_and_aggregation_units(self):
        trace = Trace(torch.zeros(2), torch.empty(0, 0, 10), torch.empty(0, 0, 2),
                      torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.long), torch.empty(0))
        edge, token = source.step_losses(trace, 0)
        empty = dict(edges=0, edge_nll=edge.sum().item(), token_nll=token.sum().item())
        result = source.summarize_structure([empty])
        self.assertEqual((result['edge_nll_per_graph'], result['token_nll_per_graph']), (0., 0.))
        self.assertEqual((result['edge_nll_per_step'], result['token_nll_per_step']), (None, None))
        result = source.summarize_structure([empty, dict(edges=3, edge_nll=9., token_nll=6.)])
        self.assertEqual(result, dict(graph_count=2, edge_count=3, edge_nll_per_graph=4.5, token_nll_per_graph=3.,
                                      edge_nll_per_step=3., token_nll_per_step=2.))


def _synthetic_source(root, setting, seed):
    """Construct a P1-only fixture, with no target role, evaluation file, or prediction."""
    raw = smoke_fixture.make_fixture(root / 'toy')
    s2 = root / 's2'
    s2.mkdir()
    plan = p1.registration(s2, data_file=raw, smoke=True, create=True)
    directory = s2 / 'inputs'
    spec = plan['datasets']['Mutagenicity']
    schema, _ = full_inputs._feature_index(directory, 'Mutagenicity', spec, typed=True)
    ids = np.load(Path(plan['index_dir']) / 'node_Mutagenicity_1.npy').tolist()
    write_json(directory / setting / 'domains.json', {'1': ids})
    # Same synthetic label rule as smoke_fixture.make_fixture, restricted to P1.
    labels = {i: (i % 2) ^ ((i // 2) % 2) for i in ids}
    roles, classes = fixed_inputs._stratified_source(ids, labels, setting, 1, seed, plan['source_split'],
                                                     plan['source_train_fraction'])
    path = directory / full_inputs._source_manifest(setting, 1, seed)
    sidecars = {role: f'{role}-labels.json' for role in roles}
    for role, members in roles.items():
        write_json(path.parent / sidecars[role], {str(i): labels[i] for i in members})
    manifest = full_inputs._graph_manifest(path, schema, directory)
    write_json(path, manifest | dict(setting=setting, source=1, seed=seed, roles=roles,
                                     class_values=classes, source_labels=sidecars))
    files = {str(p.relative_to(directory)): digest(p) for p in directory.rglob('*.json')}
    write_json(directory / 'inputs.json', dict(version=1, config_sha256=digest(s2 / 'config.json'),
               protocol_sha256=digest(s2 / 'protocol.json'), files=files,
               split={k: plan[k] for k in fixed_inputs.SPLIT_FIELDS}))
    units.train(s2, plan, setting, seed, 1)
    return s2, plan


class SourceArmTests(unittest.TestCase):
    def test_resume_paired_shuffle_and_authenticated_source_reuse(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        self.addCleanup(torch.use_deterministic_algorithms, torch.are_deterministic_algorithms_enabled())
        setting, seed = 'mutagenicity_node', 3405
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            root = Path(tmp)
            s2, s2plan = _synthetic_source(root, setting, seed)
            frozen = units.source_dir(s2, setting, seed)
            source_sha = digest(frozen / 'SOURCE.json')
            s3root = root / 's3' / setting
            s3._run_unit(s2, s2plan, s3root, setting, 1, source_sha=source_sha, s3_plan_sha='toy-s3')
            design = source.protocol.plan()
            design['reference']['s3_seed3405_lambda0'][setting] = dict(
                checkpoint_sha256=digest(s3root / 'cela/source.pt'), validation_sha256=digest(s3root / 'validation.json'))
            run = root / 's4a'
            write_json(run / 'registration.json', dict(run='toy-s4a'))
            freeze = dict(sources={f'{setting}/P1-seed{seed}': source_sha})
            opened_labels = set()
            path_open = Path.open

            def scoped_open(path, *args, **kwargs):
                if (set(path.parts).intersection({'target', 'directions', 'score'}) or path.name.startswith('evaluation-')
                        or path.name.endswith('_graph_labels.txt')):
                    self.fail(f'Unexpected input outside the P1 source: {path}')
                if path.name.endswith('-labels.json'):
                    opened_labels.add(path.name)
                return path_open(path, *args, **kwargs)

            with (patch.object(source.protocol, 'plan', return_value=design),
                  patch.object(source.protocol, 'references', return_value=(s2plan, freeze)),
                  patch.object(source.protocol, 'S2', s2), patch.object(source.protocol, 'S3_SOURCE', s3root.parent),
                  patch.object(Path, 'open', scoped_open)):
                save = source.trainer.save

                def stop(path, payload, **kwargs):
                    save(path, payload, **kwargs)
                    if path.name == 'latest.pt' and payload['epoch'] == 1:
                        raise InterruptedError('synthetic epoch-boundary restart')

                with patch.object(source.trainer, 'save', side_effect=stop), self.assertRaises(InterruptedError):
                    source.run_source(run, setting, seed, 'cela_lambda01', workers=1)
                receipt_path = source.protocol.source_dir(run, setting, seed, 'cela_lambda01') / 'receipt.json'
                self.assertFalse(receipt_path.exists())
                result = source.run_source(run, setting, seed, 'cela_lambda01', workers=2)
                self.assertEqual(read_json(receipt_path), result)
                self.assertEqual(result['origin'], 'new')
                self.assertEqual(result['checkpoint_sha256'], digest(result['checkpoint']))
                cp = source._load(result['checkpoint'])
                self.assertEqual(cp['settings']['joint_weight'], 0.1)
                self.assertEqual(cp['s4a_registration_sha256'], digest(run / 'registration.json'))
                self.assertEqual(result['selected_epoch'], cp['validation_ce'].index(min(cp['validation_ce'])) + 1)
                self.assertEqual([row['id'] for row in result['graphs']], result['source_identity']['val_ids'])
                self.assertAlmostEqual(result['classification']['classification_nll'], min(cp['validation_ce']))
                self.assertEqual(result['structure']['edge_count'], sum(r['edges'] for r in result['graphs']))
                with patch.object(source.trainer, 'train', side_effect=AssertionError('unexpected training')):
                    self.assertEqual(source.run_source(run, setting, seed, 'cela_lambda01', workers=1), result)
                    s2val = read_json(frozen / 'validation.json')
                    for arm, key in [('gine_meanmax', 'gine_meanmax'), ('wl_svm', 'wl_svm'), ('cela_lambda1', 'zero')]:
                        reused = source.run_source(run, setting, seed, arm, workers=1)
                        self.assertEqual(reused['origin'], 's2')
                        self.assertEqual(reused['classification'], source._classification(s2val['methods'][key]['overall'], [0, 1]))
                        self.assertEqual(reused['structure'] is None, arm != 'cela_lambda1')
                    reused = source.run_source(run, setting, seed, 'cela_lambda0', workers=1)
                    self.assertEqual(reused['origin'], 's3')
                    self.assertEqual(reused['source_identity'], result['source_identity'])
                    self.assertEqual([r['order_sha256'] for r in reused['graphs']], [r['order_sha256'] for r in result['graphs']])
                    design['reference']['s3_seed3405_lambda0'][setting]['validation_sha256'] = 'f' * 64
                    with self.assertRaisesRegex(ValueError, 'checksum'):
                        source.run_source(run, setting, seed, 'cela_lambda0', workers=1)
                    freeze['sources'][f'{setting}/P1-seed{seed}'] = '0' * 64
                    with self.assertRaisesRegex(ValueError, 'seal'):
                        source.run_source(run, setting, seed, 'wl_svm', workers=1)
            self.assertEqual(opened_labels, {'train-labels.json', 'val-labels.json'})
