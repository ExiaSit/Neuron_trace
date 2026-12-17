import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from vendor.pylib.swc_handler import resample_swc_physical, resample_swc_physical_core


def run(lines, pitch=(1, 1, 1), loss=.01):
    rows, _, audit = resample_swc_physical_core(lines.splitlines(), pitch, max_arc_loss=loss)
    return np.loadtxt(rows, ndmin=2), audit


class TestPhysicalResampling(unittest.TestCase):
    def test_singleton_and_type(self):
        a, _ = run('34 274 12.12345678 24 18 8 -1')
        np.testing.assert_array_equal(a, [[1, 1, 12.12345678, 24, 18, 8, -1]])

    def test_boundary_fork_retains_all_exits(self):
        a, audit = run('8 274 1 1 0 2 -1\n3 17 1 1 0 3 8\n7 13 1 2 0 1 3\n9 9 0 1 0 1 3')
        self.assertEqual(audit['key_ids'][8], audit['key_ids'][3])
        self.assertEqual(audit['merged'][0]['exits'], [7, 9])
        np.testing.assert_array_equal(a[:,6], [-1,1,1])
        np.testing.assert_array_equal(a[:,1], [1,3,3])
        self.assertEqual(a[0,5], 2)

    def test_anisotropic_and_fractional(self):
        a, _ = run('4 33 1 1 1 2 -1\n40 3 1 1 2.1 1 4', (1,1,2))
        np.testing.assert_allclose(a[:,4], [1,1.5,1.8,2.1])
        self.assertEqual(a[-1,5],1)

    def test_keep_very_close_distinct_tip(self):
        a, _ = run('1 1 1 1 0 2 -1\n2 3 1.000001 1 0 1 1')
        self.assertEqual(len(a),2)
        self.assertEqual(a[1,2],1.000001)

    def test_intervening_duplicate(self):
        a, _ = run('1 1 0 0 0 3 -1\n2 3 0 0 0 1 1\n3 3 1 0 0 1 2')
        np.testing.assert_array_equal(a[:,5],[3,1])

    def test_coincident_siblings(self):
        a, _ = run('4 1 0 0 0 2 -1\n7 3 1 0 0 1 4\n9 3 1 0 0 1 4')
        np.testing.assert_array_equal(a[:,6],[-1,1,1])

    def test_short_out_and_back(self):
        a, _ = run('8 1 0 0 0 2 -1\n7 3 0.3 0 0 1 8\n9 3 0 0 0 1 7', loss=None)
        np.testing.assert_array_equal(a[:,2], [0,.3,0])

    def test_original_bend(self):
        a, audit = run('8 1 0 0 0 2 -1\n7 3 0.6 0 0 1 8\n9 3 0.6 2.5 0 1 7')
        self.assertEqual(audit['bend_anchors'], 1)
        self.assertAlmostEqual(np.linalg.norm(np.diff(a[:,2:5],axis=0),axis=1).sum(), 3.1)

    def test_invalid_tree(self):
        for extra in ['2 3 1 0 0 1 3', '2 3 1 0 0 1 2', '2 3 1 0 0 1 -1', '1 1 0 0 0 2 1']:
            with self.assertRaises(ValueError):
                run('1 1 0 0 0 2 -1\n'+extra)

    def test_path_output(self):
        with TemporaryDirectory() as d:
            p = Path(d)/'in.swc'
            q = Path(d)/'out.swc'
            p.write_text('# test\n17 3 0 0 0 2 -1\n')
            resample_swc_physical(p, q, (1,1,1))
            self.assertTrue(q.read_text().startswith('# test\n1 1'))
            with self.assertRaises(FileExistsError):
                resample_swc_physical(p,p,(1,1,1))
