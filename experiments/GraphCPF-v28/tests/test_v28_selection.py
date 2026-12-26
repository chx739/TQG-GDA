"""Selection tests use invented ACC matrices only."""
import numpy as np
import unittest

import v28_protocol as protocol
from v28_selection import parameters, pick


class TestSelection(unittest.TestCase):
    def test_registered_keys(self):
        self.assertEqual(protocol.grid_manifest()['G']['default_id'],'G102088')
        self.assertEqual(parameters(102088)[1],protocol.CFG['defaults'])
        self.assertIn('S120',parameters(194400+120)[0])
        self.assertIn('S122',parameters(194400+121)[0])
        self.assertIn('S242',parameters(194641)[0])
        self.assertRaises(ValueError,parameters,194642)

    def test_ranks_not_mean(self):
        z=np.array([[95,70,60]]*5+[[10,70,90]],dtype=float)
        i,r=pick(z)
        self.assertEqual(i,1)
        self.assertEqual(z.mean(0).argmax(),0)
        self.assertEqual(r[:,1].tolist(),[2]*6)
        first,_=pick(np.column_stack((z,z[:,1]+5e-8)))
        self.assertEqual(first,1)
        z[1,1]=np.nan
        self.assertRaises(ValueError,pick,z)

    def test_complete_comparator(self):
        z=np.zeros((6,194642))
        z[:4,800]=.1
        z[4:,190000]=.1
        i,_=pick(z)
        self.assertEqual(i,800)
