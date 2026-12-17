"""Port the registered APP2 union and routed candidate construction to an arbitrary section.

Use 1-µm sampling and a 2-µm world grid, as in the P00115 graph.py and
routes.py. Preserve the closed original parent/child paths; coincident grid
cells merge across sources. No manual skeletons or learned scores are read.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, dijkstra
from scipy.spatial import cKDTree

HERE=Path(__file__).resolve().parent
GRID_UM=2.

def read(p):
    return json.loads(Path(p).read_text())

def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def save(p,value):
    Path(p).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')

def transform(x,rec,pix):
    return ((x+.5)*np.asarray(rec['scale'])+rec['offset']-.5)*pix

def pack(ix,shape):
    return (ix[:,2]*shape[1]+ix[:,1])*shape[0]+ix[:,0]

def unpack(key,shape):
    return np.column_stack([key%shape[0],key//shape[0]%shape[1],key//(shape[0]*shape[1])])

def index_grid(x,shape):
    return np.clip(np.floor(x/GRID_UM+.5).astype(np.int64),0,shape-1)

def tree(path):
    a=np.loadtxt(path,ndmin=2)
    if a.shape[1]<7 or not np.isfinite(a[:,:7]).all():
        raise ValueError(f'{path}: bad SWC data')
    ids=a[:,0].astype(np.int64); parent=a[:,6].astype(np.int64)
    if len(set(ids))!=len(ids) or not np.array_equal(ids,a[:,0]) or not np.array_equal(parent,a[:,6]):
        raise ValueError(f'{path}: invalid node IDs')
    root,=np.flatnonzero(parent<0)
    m={nid:i for i,nid in enumerate(ids)}
    c=np.flatnonzero(parent>=0)
    p=np.array([m[v] for v in parent[c]],int)
    g=csr_matrix((np.ones(len(c),'u1'),(p,c)),shape=(len(a),len(a)))
    order=breadth_first_order(g,root,directed=True,return_predecessors=False)
    if len(order)!=len(a):raise ValueError(f'{path}: cyclic or disconnected')
    return a,p,c,int(root),order

def graph_inputs(rows,section,out):
    pix=np.array(section['spacing_xyz'],float)
    dims=np.array(section['shape_xyz'],int)
    shape=np.floor((dims-1)*pix/GRID_UM+.5).astype(np.int64)+1
    if min(pix)<=0 or min(shape)<1:raise ValueError('invalid section geometry')
    uniq=[];arcs=[];radii=[];source=[];observed_edges=[];rootkey=[];records=[]
    for i,rec in enumerate(rows):
        a,p,c,root,order=tree(rec['input']);xyz=transform(a[:,2:5],rec,pix)
        seed=np.array(rec['seed_um']);gap=float(np.linalg.norm(xyz[root]-seed))
        if ((xyz<-2)|(xyz>(dims*pix+2))).any():raise ValueError(f'{rec["id"]} outside original scene bounds')
        arc=np.zeros(len(a));arc[root]=gap
        par=np.full(len(a),-1,int);par[c]=p;delta=xyz[c]-xyz[p];length=np.linalg.norm(delta,axis=1)
        dist=np.zeros(len(a));dist[c]=length
        for v in order[1:]:arc[v]=arc[par[v]]+dist[v]
        rk=pack(index_grid(xyz[[root]],shape),shape)[0];rootkey.append(rk)
        if len(c):
            n=np.maximum(1,np.ceil(length).astype(np.int64));num=n+1;edge=np.repeat(np.arange(len(c)),num)
            j=np.arange(len(edge))-np.repeat(num.cumsum()-num,num);t=j/n[edge]
            sample=xyz[p[edge]]+delta[edge]*t[:,None]
            keys=pack(index_grid(sample,shape),shape)
            r=arc[p[edge]]+length[edge]*t
            # Keep the observed source radii and use the physical geometric-mean voxel pitch for display.
            radius=(a[p[edge],5]+t*(a[c[edge],5]-a[p[edge],5]))*np.cbrt(np.prod(pix*rec['scale']))
            keep=(edge[1:]==edge[:-1])&(keys[1:]!=keys[:-1])
            observed_edges.append(np.unique(np.sort(np.column_stack([keys[:-1][keep],keys[1:][keep]]),axis=1),axis=0))
        else:
            keys=np.array([rk]);r=np.array([gap]);radius=a[[root],5]*np.cbrt(np.prod(pix*rec['scale']))
        ix=np.lexsort((r,keys))
        first=ix[np.r_[True,keys[ix][1:]!=keys[ix][:-1]]]
        uniq.append(keys[first]);arcs.append(r[first].astype("f4"));radii.append(radius[first])
        source.append(np.full(len(first),i,'i2'))
        records.append({**rec,'id':str(rec['id']),'sha':digest(rec['input']),'nodes':len(a),'seed_um':seed.tolist(),'root_offset_um':gap})
    keys,inv=np.unique(np.concatenate(uniq),return_inverse=True)
    original_edge=np.unique(np.vstack(observed_edges),axis=0) if observed_edges else np.empty((0,2),'i8')
    edges=np.searchsorted(keys,original_edge).astype('i')
    src=np.concatenate(source);arc=np.concatenate(arcs);rad=np.concatenate(radii)
    ix=np.lexsort((src,arc,inv));sorted_vertices=inv[ix]
    first_mask=np.r_[True,sorted_vertices[1:]!=sorted_vertices[:-1]]
    rank=np.arange(len(ix))-np.maximum.accumulate(np.where(first_mask,np.arange(len(ix)),0))
    kept=rank<4;rank4=rank[kept];ix4=ix[kept];n=len(keys)
    best=np.full((n,4),-1,'i2');route=np.full((n,4),np.inf,'f4')
    best[inv[ix4],rank4]=src[ix4];route[inv[ix4],rank4]=arc[ix4]
    pos=(unpack(keys,shape)*GRID_UM).astype('f4');seeds=np.asarray([r['seed_um'] for r in records])
    count=np.bincount(inv).astype('i2')
    nearest=cKDTree(seeds).query(pos,k=np.arange(1,min(6,len(seeds))+1))[1]
    ids=np.full((n,10),-1,'i2');ids[:,:4]=best;ids[:,4:4+nearest.shape[1]]=nearest
    for j in range(1,ids.shape[1]):
        ids[(ids[:,:j]==ids[:,j,None]).any(1),j]=-1
    roots=np.searchsorted(keys,rootkey).astype('i')
    if not np.array_equal(keys[roots],rootkey) or len(set(roots))!=len(roots):
        raise ValueError('Somata share one grid vertex or an APP2 root failed to map')
    np.savez(out/'graph.npz',key=keys,xyz_um=pos,edges=edges,ids=ids,route=route,count=count,seeds=seeds.astype('f4'),radius_um=rad[ix[first_mask]].astype('f4'))
    # Preserve each individual APP2 visit map, including cells outside the nearest four origins.
    np.savez_compressed(out/'source_visits.npz',vertex=inv.astype('i4'),owner=src,root_path_um=arc.astype('f4'))
    save(out/'inputs.json',records)
    save(out/'geometry.json',{**section,'shape_xyz':shape.tolist(),'grid_um':GRID_UM,'native_shape_xyz':dims.tolist(),'native_spacing_um_xyz':pix.tolist(),'origin_um_xyz':[0.,0.,0.], 'cell_order':[r['id'] for r in records]})
    return records,pos,edges,roots,ids,count

def routes(pos,edges,roots,ids,rows,out):
    length=np.linalg.norm(pos[edges[:,0]].astype(float)-pos[edges[:,1]],axis=1)
    base=csr_matrix((length,(edges[:,0],edges[:,1])),shape=(len(pos),len(pos)))
    g=base+base.T
    ncomponent,comp=connected_components(g,directed=False)
    rootn=np.bincount(comp[roots],minlength=ncomponent)
    if np.any(rootn==0):raise ValueError('Mixed graph includes orphaned component')
    best=np.full((len(pos),2),np.inf,'f4');top=np.full(best.shape,-1,'i2')
    dist=np.full(ids.shape,np.inf,'f4')
    for i,root in enumerate(roots):
        d=dijkstra(g,indices=int(root),limit=1200).astype('f4')+rows[i]['root_offset_um']
        v,c=np.nonzero(ids==i);dist[v,c]=d[v]
        first=d<best[:,0];second=(~first)&(d<best[:,1])
        best[first,1]=best[first,0];top[first,1]=top[first,0]
        best[first,0]=d[first];top[first,0]=i
        best[second,1]=d[second];top[second,1]=i
    union=np.column_stack([ids,top]);gd=np.column_stack([dist,best])
    for i in range(ids.shape[1],union.shape[1]):
        union[(union[:,:i]==union[:,i,None]).any(1),i]=-1
    # Matches original fallback only for >1200-um graph paths; never used as a cut rule.
    euclid=cKDTree(np.asarray([r['seed_um'] for r in rows])).query(pos)[1]
    nearest=np.where(top[:,0]>=0,top[:,0],euclid)
    np.savez(out/'routes.npz',ids=union,dist=gd,graph_base=nearest,root=roots)
    return {'components':int(ncomponent),'components_with_multiple_roots':int((rootn>1).sum()),'cells_in_competition_components':int(rootn[rootn>1].sum()),'vertices_in_competition_components':int((rootn[comp]>1).sum()),'component_of_root':comp[roots].tolist(),'vertices_with_two_reachable_somata_within_1200um':int(np.isfinite(best[:,1]).sum()),'cells_per_component':rootn.tolist()}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=HERE.parent/'input');p.add_argument('--output',type=Path,default=HERE)
    a=p.parse_args();raw=read(a.input/'cells.json');rows=sorted((r for r in raw if r.get('input')),key=lambda r:str(r['id']))
    section=read(a.input/'section.json')
    if not rows:raise ValueError('No verified APP2 inputs')
    a.output.mkdir(parents=True,exist_ok=True)
    rows,pos,edge,roots,ids,count=graph_inputs(rows,section,a.output)
    summary=routes(pos,edge,roots,ids,rows,a.output)
    save(a.output/'graph_summary.json',{**summary,'cells':len(rows),'vertices':len(pos),'edges':len(edge),'shared_app2_vertices':int((count>1).sum()),'root_gap_um_max':max(r['root_offset_um'] for r in rows),'builder_sha256':digest(Path(__file__)),'manifest_sha256':digest(a.input/'cells.json'),'grid_step_um':GRID_UM,'source_sample_spacing_um':1.,'geodesic_limit_um':1200})
    print(read(a.output/'graph_summary.json'),flush=True)
if __name__=='__main__':main()
