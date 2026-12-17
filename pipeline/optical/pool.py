"""Measure full-resolution archived H5 fluorescence in and around independently selected target fields."""
import argparse,hashlib,json,os,struct,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2,h5py,numpy as np
from scipy.stats import spearmanr

def layout(path, channel, shape):
    with h5py.File(path) as f:
        key = str(channel) if str(channel) in f else '0'
        level, = [g for g in f[key].values() if tuple(g.attrs['levelRes']) == tuple(shape)]
        ds = level[next(iter(level))]
        packed = ds.dtype.subdtype
        if packed is None:
            if key != str(channel):
                raise ValueError('Requested native channel is absent')
            return (key, 1)
        dtype, axes = packed
        if dtype != np.dtype('<u2') or len(axes) != 1 or (not 0 <= channel < axes[0]):
            raise ValueError(f'Invalid packed native channel for {ds.dtype}: {channel}')
        return (key, axes[0])
def save(p,v):
    t=p.with_suffix('.partial');t.write_text(json.dumps(v,indent=2,allow_nan=False));t.replace(p)
def run(doc,workers):
    st=time.monotonic();reg=Path(doc);out=reg/'optical';out.mkdir(exist_ok=True,parents=True)
    if (out/'pool.json').is_file():return
    rows=json.loads((reg/'input/cells.json').read_text())
    meta=json.loads((reg/'input/section.json').read_text())
    pitch=np.asarray(meta['spacing_xyz']);f=max(1,int(round(1/pitch[0])))
    byte=Path(meta['v3draw']);ch=meta['channel']
    if meta['h5']:
        hfile=Path(meta['h5'])
        key,packed=layout(hfile,ch,meta['shape_xyz'])
    else:
        from pipeline.roi_from_raw import write, verify_written_roi
        hfile=out/'native_roi.h5'
        boxes=[]
        for row in rows:
            low=np.array(row['offset'][:2]);high=low+np.array(row['scale'][:2])*np.array(row['shape_zyx'][::-1][:2])
            boxes.append((low-(100/pitch[:2]+220*f),high+(100/pitch[:2]+220*f)))
        if not hfile.exists():
            tmp=out/'roi.pending.h5'
            write(meta['raw16'],tmp,meta['shape_xyz'],ch,boxes)
            tmp.replace(hfile)
        save(out/'native_roi_check.json',verify_written_roi(meta['raw16'],hfile,ch))
        key,packed='0',1
    with byte.open('rb') as fi:hd=fi.read(43)
    assert hd[:27]==b'raw_image_stack_by_hpengL\x01\x00'
    nx,ny,nz,nc=struct.unpack('<4I',hd[27:]);assert nc>ch
    ox=(nx+f-1)//f;oy=(ny+f-1)//f
    # 192x192 optical skeleton blocks plus a 100um context margin for the network and terminal features.
    blocks=set();windows=[]
    for row in rows:
        if row.get('offset') is None:
            seed=np.asarray(row['seed_um'])/pitch
            low=seed[:2]-760;high=seed[:2]+760
        else:
            low=np.asarray(row['offset'][:2]);high=low+np.asarray(row['scale'][:2])*np.asarray(row['shape_zyx'][::-1][:2])
        low=np.maximum(0,(low-100/pitch[:2])/f/192).astype(int);high=np.minimum(np.array([ox,oy])-1,(high+100/pitch[:2])/f).astype(int)//192
        blocks.update((i*192,j*192) for i in range(low[0],high[0]+1) for j in range(low[1],high[1]+1))
    for x,y in blocks: windows.append([max(0,(x-14)*f),max(0,(y-14)*f),min(nx,(x+206)*f),min(ny,(y+206)*f)])
    win=np.array(windows,int)
    samples=[];tiles=[]
    jobs=[[] for _ in range(nz)]
    with h5py.File(hfile) as h:
        lev,= [g for g in h[key].values() if tuple(g.attrs['levelRes'])==(nx,ny,nz)]
        levname=lev.name
        for ds in lev.values():
            x,y,z0=map(int,ds.attrs['levelMinPt']);xx,yy,zz=map(int,ds.attrs['levelMaxPt'])
            if not np.any((win[:,0]<xx)&(win[:,2]>x)&(win[:,1]<yy)&(win[:,3]>y)):continue
            assert (ds.dtype==np.dtype('<u2') if packed==1 else ds.dtype.subdtype==(np.dtype('<u2'),(packed,))) and ds.compression is None and ds.id.get_create_plist().get_nfilters()==0
            assert z0==0 and zz==nz and ds.chunks[0]==1
            hh,ww=ds.chunks[1:];assert hh>=yy-y and ww>=xx-x
            tiles.append((x,y,xx,yy))
            for z in range(nz):
                c=ds.id.get_chunk_info_by_coord((z,0,0));assert c.size==hh*ww*2*packed and c.byte_offset is not None and c.filter_mask==0
                jobs[z].append((c.byte_offset,c.size,(x,y,xx,yy,hh,ww)))
            if len(samples)<8:
                # Spot-check native chunk bytes against the library reader, then spatial correspondence to the native U8.
                z=(29*len(samples)+nz//2)%nz;cx=(x+xx)//2;cy=(y+yy)//2;w=min(60,xx-cx)
                samples.append([z,cy,cx,ds[z,cy-y,cx-x:cx-x+w].reshape(w,packed)[:,ch if packed>1 else 0].tolist()])
    assert tiles
    X=np.array(tiles);xmin=(X[:,0].min()//f)*f;ymin=(X[:,1].min()//f)*f;xmax=min(nx,((X[:,2].max()+f-1)//f)*f);ymax=min(ny,((X[:,3].max()+f-1)//f)*f)
    tmp=out/'image.pending.npy';img=np.lib.format.open_memmap(tmp,mode='w+',dtype='u2',shape=(nz,oy,ox))
    fd=os.open(hfile,os.O_RDONLY);fd8=os.open(byte,os.O_RDONLY)
    sig=[];got8=[]
    for z,y,x,arr in samples:
        sig.extend(arr);got8.extend(os.pread(fd8,len(arr),43+nx*(ny*(z+ch*nz)+y)+x))
    os.close(fd8);corr=float(spearmanr(sig,got8).statistic)
    print(doc,'H5 tiles',len(tiles),'of native scene; ROI blocks',len(blocks),'H5-U8 correlation',corr,flush=True)
    def one(z):
        plane=np.zeros((ymax-ymin,xmax-xmin),'u2')
        chunks=sorted(jobs[z]);groups=[];end=-1
        for c in chunks:
            off,size,box=c
            if not groups or off-end>128*1024 or off+size-groups[-1][0][0]>24*1024**2:groups.append([])
            groups[-1].append(c);end=off+size
        for group in groups:
            base=group[0][0];end=group[-1][0]+group[-1][1]
            raw=os.pread(fd,end-base,base)
            if len(raw)!=end-base:raise IOError('short H5 chunk read')
            for off,size,(x,y,xx,yy,hh,ww) in group:
                a=np.frombuffer(raw,dtype='<u2',count=size//2,offset=off-base).reshape(hh,ww,packed)[:,:,ch if packed>1 else 0]
                plane[y-ymin:yy-ymin,x-xmin:xx-xmin]=a[:yy-y,:xx-x]
        for zi,y,x,arr in samples:
            if z==zi:assert np.array_equal(plane[y-ymin,x-xmin:x-xmin+len(arr)],arr)
        if plane.shape[0]%f or plane.shape[1]%f:plane=np.pad(plane,((0,(-plane.shape[0])%f),(0,(-plane.shape[1])%f)),mode='edge')
        pooled=cv2.resize(plane,(plane.shape[1]//f,plane.shape[0]//f),interpolation=cv2.INTER_AREA)
        img[z,ymin//f:ymin//f+pooled.shape[0],xmin//f:xmin//f+pooled.shape[1]]=pooled
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(workers) as ex:
        for z,_ in enumerate(ex.map(one,range(nz))):
            if z%50==0:print('pooled',z,nz,round(time.monotonic()-st,1),flush=True)
    os.close(fd);img.flush();del img;tmp.replace(out/'image.npy')
    save(out/'blocks.json',sorted(blocks))
    save(out/'pool.json',dict(h5=str(hfile),packed_h5_components=packed,selected_native_channel=ch,v3draw=str(byte),h5_group=levname,native_shape_xyz=[nx,ny,nz],native_pitch_um_xyz=pitch.tolist(),pool_xy=f,pool_center_native_xyz=[(f-1)/2,(f-1)/2,0],pooled_pitch_um_xyz=(pitch*[f,f,1]).tolist(),selected_native_tiles=len(tiles),selected_tile_boxes=tiles,physical_margin_um=100,library_h5_direct_chunk_checks=len(samples),h5_v3draw_sample_correlation=corr if np.isfinite(corr) else None,seconds=time.monotonic()-st))
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('doc');ap.add_argument('--workers',type=int,default=4);v=ap.parse_args();run(v.doc,v.workers)
