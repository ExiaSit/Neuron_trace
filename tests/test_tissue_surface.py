import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from algorithms.tracing.tissue_surface import BrightSurface, filter_additions


def stack():
    z = np.arange(80)[:,None,None]
    tissue = 10/(1+np.exp(-(z-24)))
    face = 40*np.exp(-((z-24)/2.5)**2)
    return np.broadcast_to(3+tissue+face,(80,128,128)).copy()


def run(volume, coords, parents, keep=(), seed=(20,64,36)):
    swc = np.array([[i+1,3,*coord,1,parent] for i,(coord,parent) in enumerate(zip(coords,parents))],float)
    allowed = set(range(2,len(swc)+1))-set(keep)
    return filter_additions(swc,allowed,BrightSurface(volume,(1,1,1)),seed)


class TissueSurface(unittest.TestCase):
    def test_sheet_without_fiber_vs_visible_surface_fiber(self):
        x = np.arange(40,81,2)
        coords = [(v,64,24) for v in x]
        parents = [-1,*range(1,len(x))]
        vol = stack()
        filtered,a = run(vol,coords,parents)
        self.assertEqual(len(filtered),1)
        self.assertAlmostEqual(a['removed_um'],40)
        vol[23:26,63:66,:] += 40
        filtered,a = run(vol,coords,parents)
        self.assertEqual(len(filtered),len(x))
        self.assertFalse(a['cuts'])

    def test_reentry_other_source_short_and_unmeasured_faces(self):
        x = np.arange(40,81,2)
        coords = [(v,64,24) for v in x]
        parents = [-1,*range(1,len(x))]
        cases = [
            (stack(),coords+[(82,64,32)],parents+[len(x)],()),
            (stack(),coords,parents,(len(x),)),
            (stack(),coords[:8],parents[:8],()),
            (np.ones((80,128,128)),coords,parents,()),
        ]
        for vol,c,p,keep in cases:
            with self.subTest(nodes=len(c), protected=keep):
                result,a = run(vol,c,p,keep)
                self.assertEqual(len(result),len(c))
                self.assertFalse(a['cuts'])

    def test_only_unsupported_daughter_removed(self):
        vol = stack()
        vol[23:26,48:80,39:42] += 50
        coords = [(40,64,24)]+[(x,64,24) for x in range(42,83,2)]+[(40,y,24) for y in range(62,49,-2)]
        parents = [-1,*range(1,22),1,*range(23,len(coords))]
        result,a = run(vol,coords,parents)
        self.assertTrue(a['cuts'])
        self.assertTrue(set(range(23,len(coords)+1))<=set(result[:,0]))

    def test_gap_before_a_protected_fork_does_not_remove_its_supported_daughter(self):
        vol = stack()
        vol[23:26,63:66,67:100] += 55
        coords = [(x,64,24) for x in range(40,99,2)]
        parents = [-1,*range(1,len(coords))]
        fork = 1+(66-40)//2
        coords.append((66,65,38))
        parents.append(fork)
        result,a = run(vol,coords,parents)
        np.testing.assert_array_equal(result[:,0],np.arange(1,len(coords)+1))
        self.assertFalse(a['cuts'])


if __name__=='__main__':
    unittest.main()
