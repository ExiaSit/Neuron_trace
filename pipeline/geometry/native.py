"""Select a soma-connected subset of a native APP2 SWC. Export original seven columns verbatim."""
import argparse
import hashlib
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent

import numpy as np
from numba import njit
from scipy.spatial import cKDTree


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def samples(xyz, parent, child, step):
    delta = xyz[child]-xyz[parent]
    lengths = np.linalg.norm(delta, axis=1)
    n = np.maximum(1, np.ceil(lengths / step).astype(int))
    owner = np.repeat(np.arange(len(child)), n)
    fraction = (np.arange(len(owner))-np.repeat(np.cumsum(n)-n,n)+.5)/n[owner]
    return xyz[parent[owner]]+delta[owner]*fraction[:,None],owner,lengths


class Evidence:
    def __init__(self, graph_dir, scores_dir, grid, families, source_scores=None):
        self.rows=read(graph_dir/'inputs.json')
        self.grid=grid
        self.pitch=np.asarray(grid['native_spacing_um_xyz'])
        sx,sy,_=grid['shape_xyz']
        with np.load(graph_dir/'graph.npz') as g:keys=g['key']
        self.xyz=(np.stack([keys%sx,keys//sx%sy,keys//(sx*sy)], axis=1)*grid['step_um']
                  +np.asarray(grid['origin_um_xyz']))
        self.tree=cKDTree(self.xyz)
        with np.load(graph_dir/'routes.npz') as routes:self.ids=routes['ids']
        self.families=set(families)
        parents={'source_geometry':'geometry','source_meta':'meta'}
        base={parents.get(name,name) for name in families if name!='source' and not name.startswith('competitive_')}
        self.probs={p:np.load(scores_dir/(p+'_prob.npy'),mmap_mode='r') for p in base}
        self.native_scores=(source_scores or HERE/'source_prob.npz') if any(name.startswith('source') for name in families) else None
        assert all(p.shape==self.ids.shape for p in self.probs.values())

    def native(self, cell):
        row=self.rows[cell];path=Path(row['input'])
        if sha(path)!=row['sha']:raise ValueError(f'APP2 input differs from manifest: {path}')
        sw=np.loadtxt(path,ndmin=2,usecols=range(7))
        xyz=((sw[:,2:5]+.5)*row['scale']+row['offset']-.5)*self.pitch
        ids=sw[:,0].astype(int); lookup=dict(zip(ids,range(len(ids))))
        if len(lookup)!=len(sw):raise ValueError('Duplicate node ID')
        root,=np.flatnonzero(sw[:,6]<0)
        child=np.flatnonzero(sw[:,6]>=0)
        parent=np.full(len(sw),-1,'i')
        parent[child]=[lookup[k] for k in sw[child,6].astype(int)]
        # Source APP2 emits topologically sorted rows; reject unusable sources explicitly.
        if np.any(parent[child]>=child) or root!=0:raise ValueError('Expected ancestor-first native APP2 rows')
        pts,owner,edge_lengths=samples(xyz,parent[child],child,1.)
        _,ix=self.tree.query(pts)
        matches=self.ids[ix]==cell
        scores={}
        lengths=np.zeros(len(sw));lengths[child]=edge_lengths
        degree=np.bincount(parent[child],minlength=len(sw))
        counts=np.bincount(owner,minlength=len(child))
        chain=np.arange(len(sw))
        for i in child:
            if degree[parent[i]]==1 and parent[i]!=root:chain[i]=chain[parent[i]]
        lens=np.bincount(chain,weights=lengths,minlength=len(sw))
        def context(score):
            sums=np.bincount(chain,weights=lengths*score,minlength=len(sw))
            return np.stack((score,sums[chain]/np.maximum(lens[chain],1e-8)))
        for family,p in self.probs.items():
            v=p[ix].astype(float)
            local=(v*matches).sum(1)
            rival=np.where(~matches,v,0.).max(1)
            local=.75*local+.25*local/np.maximum(local+rival,1e-6)
            score=np.zeros(len(sw));score[child]=np.bincount(owner, weights=local, minlength=len(child))/counts
            # Average native-edge evidence along each unbranched chain; also
            # retain local evidence when a single chain switches between cells.
            scores[family]=context(score)
        if self.native_scores is not None:
            # npz handles cannot be shared between forked workers. Open lazily in the worker.
            with np.load(self.native_scores) as probabilities:
                source=np.asarray(probabilities[row['id']],dtype=float)
            if len(source)!=len(sw):raise ValueError('Edge classifier output has incorrect length')
            scores['source']=context(source)
            for family in self.probs:
                scores['source_'+family]=.55*scores['source']+.45*scores[family]
        for family in self.families:
            if family.startswith('competitive_'):
                with np.load(HERE/(family+'.npz')) as data:
                    scores[family]=context(data[row['id']])
        return sw,xyz,parent,lengths,scores


@njit(cache=True)
def select_tree(parent,lengths,score,threshold,cap,minimum_tip):
    n=len(parent);margin=np.zeros(n);keep=np.zeros(n,np.bool_);keep[0]=True
    for node in range(n-1,0,-1):
        evidence=(score[node]-threshold)*lengths[node]+margin[node]
        if evidence>0:
            keep[node]=True
            margin[parent[node]]+=min(cap,evidence)
    for node in range(1,n):keep[node]=keep[node] and keep[parent[node]]
    # Trim only complete terminal arms. Apply simultaneously, then repeat
    # until the output has no newly exposed spur below the requested length.
    if minimum_tip>0:
        while True:
            degree=np.zeros(n,np.int32)
            for node in range(1,n):
                if keep[node]:degree[parent[node]]+=1
            remove=np.zeros(n,np.bool_)
            for tip in range(1,n):
                if not keep[tip] or degree[tip]!=0:continue
                arm=lengths[tip];cur=parent[tip]
                while cur!=0 and degree[cur]==1:
                    arm+=lengths[cur];cur=parent[cur]
                if arm<minimum_tip:
                    i=tip
                    while i!=cur:
                        remove[i]=True;i=parent[i]
            if not remove.any():break
            keep[remove]=False
    return keep


def apply(data,config):
    sw,_,parent,lengths,scores=data
    edge,chain=scores[config['family']]
    w=config['chain_weight']
    score=(1-w)*edge+w*chain
    return select_tree(parent,lengths,score,config['threshold'],config['downstream_cap_um'],config['minimum_tip_um'])


def export_file(cell,data,keep,out):
    row=E.rows[cell];sw,xyz,parent,lengths,_=data
    if not keep[0] or np.any(~keep[parent[1:][keep[1:]]]):raise RuntimeError('Disconnected result')
    original=Path(row['input']).read_text().splitlines(keepends=True)
    lines=[];k=0
    for ln in original:
        if not ln.strip() or ln.lstrip().startswith('#'):
            lines.append(ln);continue
        if keep[k]:lines.append(ln)
        k+=1
    assert k==len(sw)
    path=out/(row['id']+'.swc');path.write_text(''.join(lines))
    assert np.array_equal(np.loadtxt(path,ndmin=2,usecols=range(7)),sw[keep])
    used=np.flatnonzero(keep)[1:];degree=np.bincount(parent[used],minlength=len(sw))
    return dict(id=row['id'],source=row['input'],source_sha256=row['sha'],swc_sha256=sha(path),root_id=int(sw[0,0]),
                original_nodes=len(sw),nodes=int(keep.sum()),length_um=float(lengths[keep].sum()),
                forks=int(np.sum(degree>=2)),tips=int(np.sum((degree==0)&keep))-int(keep.sum()==1))
