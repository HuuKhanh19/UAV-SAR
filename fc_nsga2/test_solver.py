"""Run with python -m unittest from this directory."""
import unittest

import numpy as np

from run import ROOT, PROTOCOL, CASES
from solver.directed_components import decompose_directed
from solver.problem import Instance
from solver.report_e1e2 import audit, search


class TestRouting(unittest.TestCase):
    def setUp(self):
        self.ins = Instance.load(ROOT/'instances/S7_nominal.json')

    def test_inputs(self):
        for case in CASES:
            instance = Instance.load(ROOT/'instances'/f'{case}.json')
            self.assertEqual(instance.metadata['instance_id'], case)
            self.assertAlmostEqual(instance.pi.sum(), 1.)
            self.assertEqual(instance.n, 576 if case.endswith('_large') else 256)
            self.assertEqual(instance.k, 3)

    def test_directed_mask(self):
        a, b = [[119],[135],[]], [[120],[119],[]]
        graph = decompose_directed(self.ins, a, b)
        self.assertEqual(graph.dag, ((1,0),))
        self.assertEqual(graph.plan(1), [[120],[135],[]])
        with self.assertRaises(ValueError):
            graph.plan(2)

    def test_ablation_operators(self):
        for method in PROTOCOL['E2']:
            with self.subTest(method=method):
                s = dict(PROTOCOL['settings'], seconds=None, population=16, max_evaluations=64)
                s['components'] = dict(s['components'], proposal_seconds=None)
                r, x, f, *_ = search(self.ins, method, 2601, s)
                self.assertEqual(r.committed_evaluations, 64)
                self.assertLess(audit(self.ins,x.tolist(),f), 1e-10)
                c = r.work.counts
                self.assertEqual(c['decode_calls'],0)
                self.assertEqual(c['ddc_mask_trials']>0,method in ('M7','A2','A3'))
                self.assertEqual(c['hv_rectangle_tests']>0,method not in ('A2','A4'))
                self.assertEqual(c['mutation_attempts']>0,method!='A3')
                self.assertEqual(c['component_groups']>0,method=='A5')
                self.assertEqual(c['crossover_attempts']>0,method!='A4')


if __name__ == '__main__':
    unittest.main()
