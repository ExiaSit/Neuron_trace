"""Port the published reach2 and terminal q04 functions to the randomly selected registered acquisition."""
import ast
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import tifffile
import joblib
from numba import njit
from scipy.sparse import coo_matrix,csr_matrix
from scipy.sparse.csgraph import breadth_first_order,dijkstra
from scipy.spatial import cKDTree
from algorithms.tracing.native_app2 import Tree,skeleton_samples
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
used={}
def bind(file,names,env):
    # Bind original numerical routines to this acquisition's arrays. Importing the original
    # experiment modules directly would load the P00115 scan/coordinates at module import time.
    original=ast.parse(file.read_text());selected=[v for v in original.body if isinstance(v,ast.FunctionDef) and v.name in names]
    assert len(selected)==len(names)
    used[str(file)]={'sha256':digest(file),'functions':[v.name for v in selected]}
    for v in selected:
        for dec in v.decorator_list:
            if isinstance(dec,ast.Call) and isinstance(dec.func,ast.Name) and dec.func.id=='njit':
                dec.keywords=[]  # compiled only in memory; numerical function is unchanged
    exec(compile(ast.Module(body=selected,type_ignores=[]),str(file),'exec'),env)
    return env
def geom(x,r):
    return ((x+.5)*np.array(r['scale'])+r['offset']-.5)*PITCH
def ends(a):
    ix={int(k):i for i,k in enumerate(a[:,0])}
    c=np.flatnonzero(a[:,6]!=-1);p=np.array([ix[int(k)] for k in a[c,6]],int)
    assert len(ix)==len(a)
    return p,c
def nodes(path,i):
    a=np.loadtxt(path,usecols=range(7),ndmin=2)
    return a,geom(a[:,2:5],CELLS[i]),*ends(a)
def swc_tree(path,r):
    a=np.loadtxt(path,usecols=range(7),ndmin=2);root,=np.flatnonzero(a[:,6]==-1);p,c=ends(a)
    adj=csr_matrix((np.ones(len(c)),(p,c)),shape=(len(a),len(a)))
    order=breadth_first_order(adj,root,directed=True,return_predecessors=False)
    assert len(order)==len(a),path
    parent=np.full(len(a),-1);parent[c]=p;rev=np.empty(len(a),int);rev[order]=np.arange(len(a))
    par=np.r_[-1,rev[parent[order[1:]]]]
    return Tree(np.c_[geom(a[order,2:5],r),a[order,5],a[order,0],par]),a[order]
def mask_points():
    # Same representative as fibers/mask_graph.py: closest observed center to each 2µm grid vertex.
    pp=[]
    for r in CELLS:
        if not r.get('skeleton_mask'):continue
        mask=tifffile.imread(r['skeleton_mask'],maxworkers=1)
        pp.append(geom(np.column_stack(np.nonzero(mask))[:,::-1],r))
    if not pp:return np.empty((0,3))
    pp=np.concatenate(pp);code=np.round(pp/2).astype(int)
    _,idx=np.unique(code,axis=0,return_inverse=True)
    dist=np.linalg.norm(pp-code*2,axis=1);ix=np.lexsort((dist,idx))
    return pp[ix[np.r_[True,np.diff(idx[ix])!=0]]]
