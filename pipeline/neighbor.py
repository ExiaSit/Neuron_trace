"""Replay frozen adjacent-mask union and APP2 in each independently registered target crop."""
import argparse
import copy
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates

from tools.strict_app2_section import ROOT,read,save,sha
from pipeline.io_clock import IOClock
STAGE=ROOT/'08_trace_app2.py'
OUT=None
CELLS=[]
SOURCES=[]

def prep(row, clock):
    cid=row['id']
    if not row.get('mask'):return dict(id=cid,usable=False,reason='No registered archived pre-repair mask.')
    cache=OUT/'cache';fgp=cache/(cid+'_fg.npy');rp=cache/(cid+'_raw.npy')
    manifest=cache/(cid+'_sources.json')
    with clock.span('input_hash'):
        identity=dict(mask_path=row['mask'],raw_path=row['image'],shape=row['shape_zyx'],mask_sha256=sha(row['mask']),raw_sha256=sha(row['image']))
    if manifest.is_file() and fgp.is_file() and rp.is_file() and read(manifest)==identity:
        return dict(id=cid,usable=True,mask_sha256=identity['mask_sha256'],raw_sha256=identity['raw_sha256'],fg=str(fgp),raw=str(rp),offset=row['offset'],scale=row['scale'],shape=row['shape_zyx'])
    with clock.span(clock.read_key(row['mask'])):fg=tifffile.imread(row['mask'],maxworkers=1)
    assert tuple(fg.shape)==tuple(row['shape_zyx'])
    with clock.span(clock.read_key(row['image'])):raw=tifffile.imread(row['image'],maxworkers=1)
    assert raw.shape==fg.shape
    with clock.span('process'):
        points=np.argwhere(fg>0).astype(np.int16)
    with clock.span('local_write'):
        np.save(fgp,points);np.save(rp,raw)
        save(manifest,identity)
    return dict(id=cid,usable=True,mask_sha256=identity['mask_sha256'],raw_sha256=identity['raw_sha256'],fg=str(fgp),raw=str(rp),offset=row['offset'],scale=row['scale'],shape=row['shape_zyx'])

def pull_sparse(sc,target,source,shape):
    off=(np.asarray(target['offset'])-source['offset'])[::-1]
    ts=np.asarray(target['scale'])[::-1];ss=np.asarray(source['scale'])[::-1]
    if np.array_equal(ts,ss):
        out=sc-np.floor(off/ss+.5).astype(np.int32)
        return out[np.all((out>=0)&(out<shape),axis=1)]
    # Exact nearest-neighbor inverse. Compute target voxels represented by each foreground source voxel.
    lo=np.ceil((sc*ss-off)/ts-.5).astype(np.int32)
    hi=np.ceil(((sc+1)*ss-off)/ts-.5).astype(np.int32)
    lo=np.maximum(lo,0);hi=np.minimum(hi,shape)
    use=np.all(lo<hi,axis=1);lo,hi=lo[use],hi[use]
    if not len(lo):return lo
    sizes=hi-lo
    pts=[lo]
    for dz,dy,dx in np.ndindex(tuple(sizes.max(axis=0))):
        shift=np.array([dz,dy,dx])
        if np.any(shift):pts.append(lo[np.all(shift<sizes,axis=1)]+shift)
    return np.concatenate(pts)

def overlap(target,source,raw,srcraw):
    ts,ss=[np.asarray(x['scale'])[::-1] for x in (target,source)]
    off=(np.asarray(target['offset'])-source['offset'])[::-1]
    shape=np.array(target['shape']);other=np.array(source['shape'])
    lo=np.maximum(0,np.ceil(-off/ts-.5).astype(int))
    hi=np.minimum(shape,np.ceil((ss*other-off)/ts-.5).astype(int))
    if np.any(hi<=lo):return None
    q=np.stack([a.ravel() for a in np.meshgrid(*(np.arange(l,h,9) for l,h in zip(lo,hi)),indexing='ij')])
    b=((q+.5)*ts[:,None]+off[:,None])/ss[:,None]-.5
    good=np.all((b>=0)&(b<=other[:,None]-1),axis=0);q,b=q[:,good],b[:,good]
    m=raw[tuple(q)];n=map_coordinates(srcraw,b,order=1,prefilter=False,output=np.float32)
    ncc=float(np.corrcoef(m,n)[0,1]) if len(m)>1 and m.std()>0 and n.std()>0 else None
    return len(m),ncc

def one(row):
    with IOClock('neighbor_cell') as clock:
        clock.item=row['id']
        return trace(row,clock)

def trace(row,clock):
    cid=row['id'];t=time.monotonic();root=OUT/'cells'/cid;root.mkdir(exist_ok=True)
    statefile=OUT/'states'/(cid+'.json')
    dest=OUT/'swc'/(cid+'.swc')
    if statefile.is_file():
        old=read(statefile)
        if old['status']=='available' and dest.is_file() and old.get('sha256')==sha(dest):return old
    try:
        target=next(s for s in SOURCES if s['id']==cid)
        if not target['usable']:raise ValueError(target['reason'])
        spec=read(row['pipeline_input_manifest']);assert Path(spec['raw']).resolve()==Path(row['image']).resolve()
        raw=np.load(target['raw'],mmap_mode='r');shape=np.array(target['shape'])
        with clock.span('local_read'):own=np.load(target['fg'])
        with clock.span('process'):union=np.zeros(shape,bool);union[tuple(own.T)]=True
        neighbors=[]
        for s in SOURCES:
            if s['id']==cid or not s['usable']:continue
            off=(np.asarray(target['offset'])-s['offset'])[::-1]
            st=np.asarray(target['scale'])[::-1];ss=np.asarray(s['scale'])[::-1]
            if np.any(off>=ss*s['shape']) or np.any(off+shape*st<=0):continue
            with clock.span('mapped_check'):result=overlap(target,s,raw,np.load(s['raw'],mmap_mode='r'))
            if result is None:continue
            n,cor=result
            if n>=1000 and cor is not None and cor<=.8:
                raise ValueError(f"Registered overlap failed the original NCC>0.8 criterion for {s['id']}: {cor:.5f}, samples={n}")
            with clock.span('local_read'):points=np.load(s['fg'])
            with clock.span('process'):
                pts=pull_sparse(points.astype(np.int32),target,s,shape)
                inds=tuple(pts.T);add=int(np.count_nonzero(~union[inds]));union[inds]=True
            neighbors.append(dict(id=s['id'],ncc=cor,samples=n,projected=len(pts),added=add))
        m=spec['metadata']
        seed=np.array([round(float(m[k])*float(m[res])/1000) for k,res in [('soma_x','xy_resolution'),('soma_y','xy_resolution'),('soma_z','z_resolution')]],int)
        pitch=np.array(row['spacing_xyz'])*row['scale']
        d=float(np.linalg.norm((seed-row['seed_local_xyz'])*pitch))
        if d>2:raise ValueError(f'Archived seed disagrees with registered soma: {d:.3f} um')
        assert np.all((seed>=0)&(seed<shape[::-1]))
        save(root/'merge_audit.json',dict(neighbors=neighbors,original=len(own),union=int(union.sum()),seed=seed.tolist(),seed_distance_um=d,seed_foreground=bool(union[tuple(seed[::-1])])))
        if not union[tuple(seed[::-1])]:raise ValueError('Verified target seed absent from union mask; no marker moved.')
        mp=root/'mask'/(cid+'.tif');mo=root/'mask_original'/mp.name
        for path in (mp,mo,root/'logs'/cid/'a'):path.parent.mkdir(parents=True,exist_ok=True)
        with clock.span('process'):pixels=union.astype('u1')*255
        with clock.span('local_write'):tifffile.imwrite(mp,pixels,compression='zlib',compressionargs={'level':1},maxworkers=2)
        del pixels
        if not mo.exists():os.link(mp,mo)
        cfg=copy.deepcopy(spec['config'])
        cfg.update(vaa3d_app2=os.environ['V084_NEIGHBOR'],app2_input_mode='mask',app2_expected_cnn_type=2)
        cfg.update(output_root=str(root),skip_existing=False,neuron_ids=[int(cid)],soma_overrides_image_xyz={},previous_swc_dirs=[],previous_app2_dirs=[],output_mask_dir=str(mp.parent),output_mip_dir=str(root/'mask_mips'),comparison_dir=str(root/'comparisons'),app2_temp_dir=str(root/'scratch'))
        spec.update(mask=str(mp),old_swcs=[],config=cfg)
        save(root/'spec.json',spec)
        with clock.span('app2_subprocess'), (root/'app2.log').open('w') as log:
            subprocess.run([sys.executable,str(STAGE),'--spec',str(root/'spec.json')],cwd=STAGE.parent,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=1800)
        sw=root/'trace_app2/down_sampled_swcs_app2'/(cid+'.swc')
        a=np.loadtxt(sw,usecols=range(7),ndmin=2);assert np.isfinite(a).all()
        assert set(a[:,6])-set(a[:,0])=={-1} and len(set(a[:,0]))==len(a)
        seed2=read(root/'logs'/cid/'app2-seed.json')['image_xyz'];assert np.array_equal(seed2,seed)
        root_xyz,=a[a[:,6]<0,2:5];delta=float(np.linalg.norm((root_xyz-seed)*pitch))
        assert delta<=12 and union[tuple(np.rint(root_xyz[::-1]).astype(int))]
        header=[line for line in sw.read_text().splitlines() if line.startswith('#')]
        assert 'app2_native_to_image_zero_based_v2' in header[0] and any('cnn_type = 2' in s for s in header)
        shutil.copy2(sw,dest);state=dict(id=cid,status='available',nodes=len(a),sha256=sha(dest),root_seed_distance_um=delta)
    except Exception as exc:
        state=dict(id=cid,status='omitted',reason=str(exc),traceback=traceback.format_exc())
    state['seconds']=round(time.monotonic()-t,3);save(statefile,state)
    print(cid,state['status'],state.get('reason',''),flush=True)
    return state

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('doc');ap.add_argument('--workers',type=int,default=4);args=ap.parse_args()
    OUT=Path(args.doc)/'neighbor';CELLS=read(OUT.parent/'input/cells.json')
    for d in ['swc','states','cache','cells']:(OUT/d).mkdir(parents=True,exist_ok=True)
    with (OUT/'cache.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (OUT/'sources.json').is_file():
            with IOClock('neighbor_sources') as clock, ThreadPoolExecutor(args.workers) as ex:
                SOURCES=list(ex.map(lambda row:prep(row,clock),CELLS))
            save(OUT/'sources.json',SOURCES)
        else:SOURCES=read(OUT/'sources.json')
    with ProcessPoolExecutor(args.workers) as ex:states=list(ex.map(one,CELLS))
    misses={s['id']:s['reason'] for s in states if s['status']=='omitted'}
    assert {f.stem for f in (OUT/'swc').glob('*.swc')}=={s['id'] for s in states}-set(misses)
    save(OUT/'availability.json',dict(stage=str(STAGE),stage_sha256=sha(STAGE),attempted=len(states),validated=len(states)-len(misses),missing_neighbor_donors=misses,per_target={s['id']:s['status'] for s in states}))
