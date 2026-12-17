import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from algorithms.tracing.soma_root_topology import SomaComponent, measured_component, normalize, registered_origin


def swc(nodes):
    return np.array([[n, 1 if p == -1 else 3, x, y, 0., 1., p] for n,p,x,y in nodes], dtype=float)


class SomaRoots(unittest.TestCase):
    def test_internal_fork_with_outside_fork_and_reentry(self):
        a = swc([(4,2,2,1),(1,-1,0,1),(2,1,1,1),(6,4,3,1),(3,2,1,2),
                 (7,6,4,1),(8,6,2,1),(9,8,1,1),(10,8,2,2),(5,3,1,3)])
        mask = SomaComponent(np.ones((1,3,3),bool), [0,0,0])
        result, audit = normalize(a, mask)
        self.assertEqual(audit['removed_ids'],[2])
        self.assertEqual(sorted(audit['reparented']),[[3,2,1],[4,2,1]])
        expected = a[a[:,0]!=2].copy()
        expected[np.isin(expected[:,0],[3,4]),6]=1
        np.testing.assert_array_equal(result,expected)
        np.testing.assert_array_equal(normalize(result,mask)[0],result)

    def test_nonconvex_soma_and_missing_seed(self):
        full=np.ones((1,3,3),bool)
        full[0,1,1]=False
        mask=SomaComponent(full,[0,0,0])
        a=swc([(1,-1,0,0),(2,1,1,0),(3,2,2,0),(4,3,2,1),(5,4,2,2),(6,5,3,2),(7,2,1,-1)])
        result,audit=normalize(a,mask)
        self.assertEqual(audit['deferred_arms'],[])
        self.assertEqual(audit['bent_exit_paths'],[[1,3,4,5]])
        expected = a.copy()
        expected[expected[:,0]==3,6]=1
        np.testing.assert_array_equal(result,expected)
        self.assertFalse(mask.contains_edge(a[0,2:5], a[4,2:5]))
        np.testing.assert_array_equal(normalize(result,mask)[0],result)
        self.assertFalse(mask.contains_edge(np.array([0.,1.,0]),np.array([2.,1.,0])))
        a[a[:,0]==1,2:4]=[1,1]
        self.assertEqual(normalize(a,mask)[1]['status'],'swc_root_outside_mask')

    def test_singleton_and_fork_outside_measured_body(self):
        mask=SomaComponent(np.ones((1,1,2),bool),[0,0,0])
        a=swc([(1,-1,0,0),(2,1,1,0),(3,2,2,0),(4,3,3,0),(5,3,2,1)])
        for original in [a,a[:1]]:
            out,audit=normalize(original,mask)
            np.testing.assert_array_equal(out,original)
            self.assertEqual(audit['status'],'unchanged')

    def test_crop_zxy_registration_and_neighbor(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);m=np.zeros((3,4,6),np.uint8)
            m[1,1,1:3]=1;m[1,1,5]=1
            tifffile.imwrite(p/'soma.tif',m,photometric='minisblack')
            (p/'crop.json').write_text(json.dumps({'bounds_order':'ZXY','bounds_1um_zxy':[7,10,10,16,20,24]}))
            spec=dict(id='12',soma_mask=str(p/'soma.tif'),soma_json=str(p/'crop.json'),raw=str(p/'raw'))
            path=p/'manifest.json';path.write_text(json.dumps(spec))
            row=dict(id='12',image=str(p/'raw'),pipeline_input_manifest=str(path),shape_zyx=[20,40,40],seed_local_xyz=[11,21,8])
            soma,info=measured_component(row)
            self.assertEqual(soma.contains([[11,21,8],[15,21,8],[11,8,21]]).tolist(),[True,False,False])
            self.assertEqual(measured_component(dict(row,seed_local_xyz=[11,21,7]))[1]['status'],'registered_seed_outside_mask')
            self.assertEqual(measured_component(dict(row,image='different.tif'))[1]['status'],'unregistered_soma_mask')

    def test_unlabelled_crop_requires_a_unique_voxel_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            raw = np.random.default_rng(7).integers(5, 900, (4,9,9), dtype=np.uint16)
            saved = np.zeros((5,3,3),raw.dtype)
            saved[:4] = raw[:,2:5,4:7]
            saved = ((saved-saved.min())/(saved.max()-saved.min())*255).astype(np.uint8)
            spec = dict(soma_json=str(p/'case.json'), raw=str(p/'raw.tif'))
            tifffile.imwrite(spec['raw'],raw,photometric='minisblack')
            crop = p/'case_0000.tif'
            tifffile.imwrite(crop,saved,photometric='minisblack')
            for order,b in [('ZYX',[0,4,2,5,4,7]),('ZXY',[0,4,4,7,2,5])]:
                origin, info = registered_origin(spec,{},np.array(b),saved.shape)
                np.testing.assert_equal(origin,[4,2,0])
                self.assertEqual(info['bounds_order'],order)
            tifffile.imwrite(crop,np.zeros_like(saved),photometric='minisblack')
            self.assertIsNone(registered_origin(spec,{},np.array(b),saved.shape)[0])
            crop.unlink()
            self.assertIsNone(registered_origin(spec,{},np.array(b),saved.shape)[0])


if __name__=='__main__':
    unittest.main()
