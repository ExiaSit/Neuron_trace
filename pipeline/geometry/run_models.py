"""Transfer the released APP2 identity checkpoints to one independently registered section.

Run without labels. Geometry feature extraction, candidate ranker, native tree features
and connected subtree decoding call their original implementations. Only section data,
byte image sampling using actual native spacing, and output paths are supplied here.
"""
import argparse
import hashlib
import importlib.util
import json
import sys
import time
import types
from pathlib import Path
import joblib
import numpy as np
import torch
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits

HERE=Path(__file__).resolve().parent
SHARED=HERE
def read(p):
    return json.loads(Path(p).read_text())
def save(p, v):
    Path(p).write_text(json.dumps(v,indent=2,allow_nan=False))
def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):h.update(chunk)
    return h.hexdigest()

def import_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    return m

def ends(a):
    lookup={int(n):i for i,n in enumerate(a[:,0])}
    if len(lookup)!=len(a):raise ValueError('Duplicate IDs')
    child=np.flatnonzero(a[:,6]>=0)
    return np.array([lookup[int(n)] for n in a[child,6]],int),child

def sample_edges(x,p,c,step,mid=False):
    edge=x[c]-x[p];length=np.linalg.norm(edge,axis=1)
    n=np.maximum(1,np.ceil(length/step).astype(int))
    count=n if mid else n+1
    owner=np.repeat(np.arange(len(p)),count)
    j=np.arange(len(owner))-np.repeat(np.cumsum(count)-count,count)
    t=(j+(.5 if mid else 0))/n[owner]
    return x[p[owner]]+edge[owner]*t[:,None],owner,t,length

def setup_context(out,graph):
    geo=read(graph/'geometry.json')
    shape=np.array(geo['shape_xyz'])
    pitch=np.array(geo['native_spacing_um_xyz'])
    step=float(geo.get('step_um',geo.get('grid_um',2)))
    origin=np.array(geo.get('origin_um_xyz',[0,0,0]))
    if step!=2. or np.any(origin!=0):raise ValueError(f'Unexpected downstream grid geometry {geo}')
    meta=read(out/'image_2um.json')
    assert np.array_equal(shape,meta['shape_xyz']) and np.allclose(pitch,meta['native_spacing_um_xyz'])
    assert np.load(out/'image_2um.npy',mmap_mode='r').shape==tuple(shape[::-1])
    combined=out/'graph_view';combined.mkdir(exist_ok=True)
    for name in ['graph.npz','routes.npz','inputs.json']:
        if not (combined/name).exists():(combined/name).symlink_to((graph/name).resolve())
    if not (combined/'image_2um.npy').exists():(combined/'image_2um.npy').symlink_to((out/'image_2um.npy').resolve())
    def grid_idx(q):return np.clip(np.floor(q/step+.5).astype(np.int64),0,shape-1)
    def keys(ix):return (ix[:,2]*shape[1]+ix[:,1])*shape[0]+ix[:,0]
    def unpack(k):return np.column_stack([k%shape[0],(k//shape[0])%shape[1],k//(shape[0]*shape[1])])
    def global_um(x,off,scale):return ((x+.5)*scale+off-.5)*pitch
    adapter=types.ModuleType('common')
    adapter.__dict__.update(np=np,D=combined,SHAPE=shape,GRID=step,PIX=pitch,read=read,save=save,sha=digest,ends=ends,sample_edges=sample_edges,
                            grid_idx=grid_idx,keys=keys,unpack=unpack,global_um=global_um)
    sys.modules['common']=adapter
    return combined,dict(step_um=step,origin_um_xyz=origin.tolist(),native_spacing_um_xyz=pitch.tolist(),shape_xyz=shape.tolist())

def feature_generation(out,combined):
    base=import_file('section_model_features',SHARED/'features.py')
    base.main()
    cont=import_file('tree_evidence',HERE/'tree_evidence.py')
    cont.B=combined;cont.P=out/'continuity';cont.P.mkdir(exist_ok=True)
    cont.main()
    lift=import_file('lift',HERE/'lift.py')
    lift.B=combined;lift.O=out
    lift.build();lift.distances()
