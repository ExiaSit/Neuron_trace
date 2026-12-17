import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from algorithms.tracing.tissue_surface import BrightSurface
from algorithms.tracing.tissue_surface_orthogonal import decide, measure
from algorithms.tracing.soma_root_topology import SomaComponent


class SurfaceSides(unittest.TestCase):
    def evaluate(self, ridge=False, native=True, mixed=False, anchor=False, soma=False, base=False):
        z,y,x = np.ogrid[:80,:110,:110]
        vol = (4+12/(1+np.exp(-(z-25)))+55*np.exp(-((z-25)/2.4)**2))+np.zeros((1,110,110))
        if ridge:
            vol += 90*np.exp(-((y-55)/1.1)**2-((z-26)/1.4)**2)
        coords = [(xx,55,25) for xx in range(32,61,2)]
        if mixed:
            coords.extend([(62,55,35),(72,55,38)])
        sw = np.array([[i+1,3,*q,1,i or -1] for i,q in enumerate(coords)],float)
        p = np.ones(3)
        mask = SomaComponent(np.ones((9,17,53),bool),[20,47,21]) if soma else None
        m = measure(sw,BrightSurface(vol,p),np.array([5,5,40]),mask,None)
        if native:
            m.native[:] = m.coarse
        dist = np.where(~m.near & anchor,1.,99.)
        ids = set(sw[1:,0].astype(int))
        args = (sw,m,set() if base else ids,ids if base else set(),mask is not None,p,dist)
        requested = np.zeros(len(dist),bool)
        decide(*args,request=requested)
        cuts,rm = decide(*args)
        self.assertTrue(not cuts or requested.any())
        return cuts,rm

    def test_sheet_and_true_surface_ridge(self):
        cuts,rm = self.evaluate()
        self.assertEqual([(c['parent'],c['child']) for c in cuts],[(1,2)])
        self.assertFalse(rm[0])
        for args in [dict(ridge=True),dict(native=False),dict(soma=True),dict(base=True)]:
            with self.subTest(args=args):
                self.assertFalse(self.evaluate(**args)[1].any())

    def test_deeper_attachment_rejoining_target(self):
        self.assertTrue(self.evaluate(mixed=True)[0][0]['mixed'])
        self.assertFalse(self.evaluate(mixed=True,anchor=True)[1].any())


if __name__=='__main__':
    unittest.main()
