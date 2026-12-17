"""Construct orientation-aware routes on the combined automated APP2 skeletons."""
from pathlib import Path
import sys
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from numba import njit
O=Path(__file__).resolve().parent
from common import GRID,read,save,ends,global_um,sample_edges,grid_idx,keys,unpack

K=16
z=(np.arange(K)+.5)/K
a=np.arange(K)*np.pi*(3-np.sqrt(5))
AX=np.column_stack((np.sqrt(1-z*z)*np.cos(a),np.sqrt(1-z*z)*np.sin(a),z))
@njit
def switches(states,offsets,dots):
    cnt=0
    for lo,hi in zip(offsets[:-1],offsets[1:]):cnt+=(hi-lo)*(hi-lo-1)//2
    s=np.empty(cnt,np.int32);t=s.copy();w=np.empty(cnt,np.float32);k=0
    for lo,hi in zip(offsets[:-1],offsets[1:]):
        for i in range(lo,hi):
            for j in range(i+1,hi):
                s[k]=i;t[k]=j
                w[k]=1.0+18*(1-dots[states[i]%K,states[j]%K])**.8
                k+=1
    return s,t,w

def build():
    g=np.load(B/'graph.npz');keys0=g['key'];all_edges=[];single=[]
    for r in read(B/'inputs.json'):
        sw=np.loadtxt(r['input'],ndmin=2);q=global_um(sw[:,2:5],np.array(r['offset']),np.array(r['scale']))
        p,c=ends(sw);samples,idx,_,lens=sample_edges(q,p,c,1.)
        direction=(q[c]-q[p])/np.maximum(lens[:,None],.00001)
        axes=np.abs(direction@AX.T).argmax(1)
        k=keys(grid_idx(samples));vx=np.searchsorted(keys0,k)
        assert np.array_equal(keys0[vx],k)
        state=vx*K+axes[idx];single.append(np.unique(state))
        keep=(idx[1:]==idx[:-1])&(state[1:]!=state[:-1])
        low=np.minimum(state[1:][keep],state[:-1][keep]);high=np.maximum(state[1:][keep],state[:-1][keep])
        all_edges.append(np.unique(low*(len(keys0)*K)+high))
    states=np.unique(np.concatenate(single))
    # Isolated soma voxels have no incident direction or orientation switch.
    # One distance slot permits their zero-cost root and does not create an edge.
    missing=np.setdiff1d(np.arange(len(keys0)),states//K)
    if len(missing):
        states=np.sort(np.r_[states,missing*K])
    vx=states//K
    offsets=np.r_[np.flatnonzero(np.r_[True,np.diff(vx)!=0]),len(vx)]
    assert np.array_equal(vx[offsets[:-1]],np.arange(len(keys0)))
    code=np.unique(np.concatenate(all_edges));u=np.searchsorted(states,code//(len(keys0)*K));v=np.searchsorted(states,code%(len(keys0)*K))
    pos=unpack(keys0)*GRID
    lengths=np.linalg.norm(pos[vx[u]]-pos[vx[v]],axis=1)
    s,t,sw=switches(states,offsets,np.abs(AX@AX.T).clip(0,1))
    print('lifted states, physical transitions, orientation switches',len(states),len(u),len(s),flush=True)
    np.savez(O/'lift_graph.npz',u=np.r_[u,s].astype('i4'),v=np.r_[v,t].astype('i4'),w=np.r_[lengths,sw].astype('f4'),offset=offsets,
             state_vertex=vx.astype('i4'),n_physical=len(u))

def distances():
    graph=np.load(B/'graph.npz');routes=np.load(B/'routes.npz');ids=routes['ids'];n=len(ids);roots=routes['root'];seeds=graph['seeds']
    q=unpack(graph['key'])*GRID
    ds,closest=cKDTree(seeds).query(q)
    lg=np.load(O/'lift_graph.npz');u,v=lg['u'],lg['v'];vx=lg['state_vertex'];offsets=lg['offset'];weights=lg['w']
    real=int(lg['n_physical'])
    best=np.full(n,np.inf,'f');runner=best.copy()
    out=np.full(ids.shape,np.inf,'f');winner=np.full(n,-1,'i2')
    # Penalize paths traversing another soma; remove the local penalty for the active root.
    near=np.where(ds<9,closest,-1)
    at=near[vx[v[:real]]];frm=near[vx[u[:real]]]
    zone=np.where(at>=0,at,frm)
    surcharge=5.
    with_barrier=weights.copy();with_barrier[:real]*=np.where(zone>=0,1+surcharge,1.)
    G=coo_matrix((np.r_[with_barrier,with_barrier],(np.r_[u,v],np.r_[v,u])),shape=(len(vx),len(vx))).tocsr()
    # Index CSR slots near each soma once; switch weights are unaffected.
    us=np.repeat(np.arange(len(vx),dtype='i4'),np.diff(G.indptr));vs=G.indices
    aa=near[vx[us]];bb=near[vx[vs]];same_node=vx[us]==vx[vs]
    near_edges=np.flatnonzero(~same_node&((aa>=0)|(bb>=0)));del same_node,us,vs
    # Access candidate slots per soma without repeatedly allocating N x K booleans.
    vs0,slot=np.where(ids>=0);order=np.argsort(ids[vs0,slot],kind='stable');hist=np.r_[0,np.cumsum(np.bincount(ids[vs0,slot],minlength=len(seeds)))]
    for i,root in enumerate(roots):
        slots=near_edges[(aa[near_edges]==i)|(bb[near_edges]==i)]
        original=G.data[slots].copy();G.data[slots]/=(1+surcharge)
        dd=dijkstra(G,indices=np.arange(offsets[root],offsets[root+1]),min_only=True,limit=1100)
        G.data[slots]=original
        bdist=np.minimum.reduceat(dd,offsets[:-1]).astype('f')
        better=bdist<best;runner=np.minimum(runner,np.where(better,best,bdist));winner[better]=i;best=np.minimum(best,bdist)
        k=order[hist[i]:hist[i+1]];out[vs0[k],slot[k]]=bdist[vs0[k]]
        if (i+1)%60==0:print(i+1,flush=True)
    xs=[]
    xs.append(np.log1p(np.minimum(out,1600))/7)
    xs.append(np.isfinite(out))
    xs.append(np.log1p(np.maximum(0,np.minimum(out,1600)-np.minimum(best[:,None],1600)))/7)
    xs.append((winner[:,None]==ids)&(ids>=0))
    xs.append(np.broadcast_to(np.log1p(np.maximum(0,np.minimum(runner,1600)-np.minimum(best,1600)))[:,None]/7,ids.shape))
    arr=np.stack(xs,axis=-1).astype('f2');arr[ids<0]=0
    assert np.isfinite(arr).all()
    np.save(O/'lift_features.npy',arr)
    save(O/'lift_summary.json',dict(states=len(vx),edges=len(u),angle_bins=K,radius_um=9,penalty=5,finite_root_routes=float((winner>=0).mean())))
if __name__=='__main__':
    build();distances()
