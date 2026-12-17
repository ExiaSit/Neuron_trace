"""Route competition before merging original APP2 trees; no manual geometry or test labels."""
from pathlib import Path
import sys, json, time
import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
P=Path(__file__).resolve().parent
from common import global_um,ends,sample_edges,keys,grid_idx,unpack,GRID,read,sha

NAMES=['tree_presence','geo_vote','curve_vote','protected_curve_vote','protected_soft','root_source_soft','min_geo','min_curve','min_protected','mean_curve_excess','mean_relative_curve','best_relative_curve','unweighted_source_curve_excess']

@njit(cache=True)
def routes(pos,indptr,indices,root,gap,soma,nearest,nearest_id,second_gap,seed_id):
    n=len(pos);seen=np.zeros(n,np.bool_);seen[root]=True;queue=np.empty(n,np.int64);queue[0]=root
    costs=np.zeros((n,3),np.float32);costs[root]=gap*2
    tangent=np.zeros((n,3));tail=1;head=0
    while head<tail:
        u=queue[head];head+=1
        core=np.linalg.norm(pos[u]-soma)
        for q in range(indptr[u],indptr[u+1]):
            v=indices[q]
            if seen[v]: continue
            queue[tail]=v;tail+=1;seen[v]=True
            delta=pos[v]-pos[u];dl=np.linalg.norm(delta);direction=delta/max(.001,dl)
            incoming=tangent[u];norm=np.linalg.norm(incoming);ca=1.
            if norm>.1:ca=max(-1.,min(1.,np.dot(direction,incoming)/norm))
            decay=np.exp(-dl/10.)
            tangent[v]=decay*incoming+(1-decay)*direction
            radial=0. if core<1. else np.dot(direction,pos[u]-soma)/core
            turn=(1-ca)*min(1,dl/3)*min(1,core/15)
            at_fork=indptr[u+1]-indptr[u]>2
            curve=dl + turn*turn*(22. if at_fork else 6.) + .5*dl*max(0.,-radial)
            # Traversing a competing soma core is costly; do not forbid it outright.
            foreign_dist=second_gap[u] if nearest_id[u]==seed_id else nearest[u]
            barrier=dl*10*max(0.,1.-foreign_dist/10.) if core>foreign_dist else 0.
            costs[v,0]=costs[u,0]+dl
            costs[v,1]=costs[u,1]+curve
            costs[v,2]=costs[u,2]+curve+barrier
    return costs

@njit(cache=True)
def accumulate(vox,pa,ch,t,cost,active,reverse,source,ids,feats,count,hard_votes):
    n=len(active);test=np.empty((n,3),np.float32)
    for i,u in enumerate(vox):
        count[u]+=1;minima=np.full(3,1e9);winner=np.zeros(3,np.int64)
        for k in range(n):
            for d in range(3):
                test[k,d]=cost[k,pa[i],d]*(1-t[i])+cost[k,ch[i],d]*t[i]
                if test[k,d]<minima[d]:
                    minima[d]=test[k,d];winner[d]=k
        hard_votes[u,active[winner[2]]]+=1
        den=0.
        for k in range(n): den+=np.exp(-(test[k,2]-minima[2])/15.)
        for j in range(ids.shape[1]):
            cid=ids[u,j]
            if cid<0:continue
            k=reverse[cid]
            if k<0:continue
            f=feats[u,j];f[0]+=1
            for d in range(3):
                if winner[d]==k:f[1+d]+=1
            soft=np.exp(-(test[k,2]-minima[2])/15.)/den
            f[4]+=soft
            if cid==source:
                f[5]=soft
                f[12]=min(test[k,1]-test[k,0],1000)
            for d in range(3):f[d+6]=min(f[d+6],test[k,d])
            excess=min(test[k,1]-test[k,0],1000.)
            rel=min(test[k,2]-minima[2],1000.)
            f[9]+=excess;f[10]+=rel;f[11]=min(f[11],rel)

def main():
    start=time.perf_counter()
    graph=np.load(B/'graph.npz');key=graph['key'];ids=np.load(B/'routes.npz')['ids'];rs=read(B/'inputs.json')
    seeds=np.array([r['seed_um'] for r in rs]);st=cKDTree(seeds)
    feats=np.zeros((*ids.shape,len(NAMES)),'f');feats[:,:,6:9]=1500.;feats[:,:,11:]=1000.
    votes=np.zeros((len(key),len(rs)),np.int16);counts=np.zeros(len(key),'i2');anchors=[]
    for i,r in enumerate(rs):
        assert sha(r['input'])==r['sha'];a=np.loadtxt(r['input'],ndmin=2)
        pos=global_um(a[:,2:5],np.array(r['offset']),np.array(r['scale']));p,c=ends(a)
        G=csr_matrix((np.ones(len(p)),(p,c)),shape=(len(pos),len(pos)));G=G+G.T
        nearest,node=cKDTree(pos).query(seeds);active=np.where(nearest<=12.)[0];assert i in active
        near,nearest_id=st.query(pos,k=2)
        rev=np.full(len(rs),-1,int);rev[active]=np.arange(len(active))
        costs=np.stack([routes(pos,G.indptr,G.indices,node[k],nearest[k],seeds[k],near[:,0],nearest_id[:,0],near[:,1],k) for k in active])
        if not len(c):
            # Count the observed soma voxel exactly once, as in graph/build.py.
            # Identical endpoints carry the measured soma distance; no physical edge is added.
            voxel=np.searchsorted(key,keys(grid_idx(pos)))
            zero=np.zeros(1,dtype=int)
            accumulate(voxel,zero,zero,np.zeros(1),costs,active,rev,i,ids,feats,counts,votes)
            anchors.append(len(active))
            continue
        samples,o,t,_=sample_edges(pos,p,c,1.);sk=keys(grid_idx(samples));ix=np.lexsort((np.linalg.norm(samples-unpack(sk)*GRID,axis=1),sk))
        sel=ix[np.r_[True,np.diff(sk[ix])!=0]];vox=np.searchsorted(key,sk[sel]);assert np.array_equal(key[vox],sk[sel])
        accumulate(vox,p[o[sel]],c[o[sel]],t[sel],costs,active,rev,i,ids,feats,counts,votes)
        anchors.append(len(active))
        if i%40==0:print(i,len(active),round(time.perf_counter()-start,1),flush=True)
    assert np.array_equal(counts,graph['count'])
    # Final feature channels stay finite even when a candidate is absent from all original trees.
    n=np.maximum(1,feats[:,:,0]);feats[:,:,9]/=n;feats[:,:,10]/=n
    for k in range(5):feats[:,:,k]/=counts[:,None]
    for k in range(6,len(NAMES)):
        feats[:,:,k]=np.log1p(np.clip(feats[:,:,k],0,1500))/7.
    feats[ids<0]=0
    best=votes.argmax(1).astype('i2');score=votes[np.arange(len(votes)),best]/counts
    with (P/'features.tmp').open('wb') as out:np.savez(out,feats=feats.astype('f2'),names=NAMES,vote_owner=best,vote_fraction=score.astype('f2'))
    (P/'features.tmp').rename(P/'features.npz')
    print('done',len(rs),np.mean(anchors),time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
