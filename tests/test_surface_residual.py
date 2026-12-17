import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from algorithms.tracing.tissue_surface import BrightSurface
from algorithms.tracing.tissue_surface_residual import LocalSheet, inspect_residual, native_ridge


class NativeStack:
    def __init__(self, vol):
        self.vol = vol
        self.checked = []
    def support(self, xyz, tangent):
        return native_ridge(self.vol,xyz,tangent,np.ones(3))


class SurfaceResidual(unittest.TestCase):
    def setUp(self):
        z = np.arange(80)[:,None,None]
        profile = 4+12/(1+np.exp(-(z-25)))+55*np.exp(-((z-25)/2.4)**2)
        self.vol = np.broadcast_to(profile,(80,128,128)).copy()
        # Eight weak microns lead onto a luminous distal process.
        self.vol[24:27,63:66,51:95] += 90
        self.tree = np.array([[i+1,3,x,64,25,1,i if i else -1] for i,x in enumerate(range(40,81))],float)
        self.ids = set(range(2,len(self.tree)+1))

    def examine(self, native, tree=None, ids=None):
        return inspect_residual(self.tree if tree is None else tree,self.ids if ids is None else ids,
                                BrightSurface(self.vol,[1,1,1]),[19,64,40],native)

    def test_weak_bridge_and_bright_distal(self):
        out,a = self.examine(NativeStack(self.vol))
        self.assertEqual(len(out),1)
        self.assertAlmostEqual(a['removed_um'],40)
        self.assertEqual(a['cuts'][0]['gap_on_arm_um'],8)

    def test_offset_fiber_visible_in_one_native_slice(self):
        native = self.vol.copy()
        native[27,64,:] += 150
        out,a = self.examine(NativeStack(native))
        self.assertFalse(a['cuts'])
        np.testing.assert_array_equal(out,self.tree)
        self.assertIn('native_ridge_visible',a['residual_groups'][0]['reasons'])

    def test_missing_native_deep_daughter_and_native_base(self):
        for tree, ids, evidence in [
                (self.tree,self.ids,None), (self.tree,set(),NativeStack(self.vol)),
                (np.vstack([self.tree,[42,3,82,64,37,1,41]]),self.ids|{42},NativeStack(self.vol))]:
            result,a = self.examine(evidence,tree,ids)
            self.assertFalse(a['cuts'])
            np.testing.assert_array_equal(result,tree)

    def test_bright_bulk_and_no_dark_exterior(self):
        p = np.full(90,3.,float)
        p[29:] = 70
        self.assertLess(abs(LocalSheet.onset(p,1.)-30),3)
        self.assertTrue(np.isnan(LocalSheet.onset(np.full(90,70.),1.)))


if __name__=='__main__':
    unittest.main()
