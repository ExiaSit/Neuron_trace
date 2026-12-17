"""Apply the frozen H5 filters and foregound network to the registered historical acquisition."""
import ast
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import numpy as np
from scipy import ndimage
from skimage.morphology import skeletonize
from pipeline.assets import models, OPTICAL, CHECKS, verify
D=Path(sys.argv[2])
MODEL=models()/OPTICAL
EXPECTED=CHECKS[OPTICAL+'/fold_0/checkpoint_final.pth']
pitch=np.array(json.loads((D/'pool.json').read_text())['pooled_pitch_um_xyz'])
layout=json.loads((D/'pool.json').read_text())
origin=np.array(layout['pool_center_native_xyz'])*layout['native_pitch_um_xyz']
LEVELS={'medium':(.52,1.35)}
NEIGHBOR=np.ones((3,3,3),'u1')
def block(job):
    vol = np.load(D / 'image.npy', mmap_mode='r')
    (x, y), mode = job
    lo = np.maximum([x - 12, y - 12], [0, 0])
    hx, hy = np.minimum([x + 192 + 12, y + 192 + 12], vol.shape[:0:-1])
    v = vol[:, lo[1]:hy, lo[0]:hx].astype('f')
    f = ndimage.gaussian_filter(v, 0.66, truncate=3.0)
    bg = ndimage.gaussian_filter(v, 3.0, truncate=2.65)
    score = (f - bg) / np.sqrt(np.maximum(bg, 45.0))
    if mode == 'medial':
        full = np.load(D / 'foreground.npy', mmap_mode='r')
        local = np.asarray(full[:, lo[1]:hy, lo[0]:hx])
        mask = local >= -8
        strong = local >= 4
    else:
        low, high = LEVELS[mode]
        mask = (score > low) & (f > 58)
        strong = score > high
    comps, n = ndimage.label(mask, NEIGHBOR)
    size = np.bincount(comps.ravel(), minlength=n + 1)
    peaks = np.bincount(comps[strong & mask], minlength=n + 1)
    keep = (size >= 10) & (peaks >= 2)
    keep[0] = False
    center = skeletonize(keep[comps])
    zv, yv, xv = np.nonzero(center[:, y - lo[1]:y - lo[1] + 192, x - lo[0]:x - lo[0] + 192])
    yloc = yv + y - lo[1]
    xloc = xv + x - lo[0]
    keys = (zv.astype('int64') * vol.shape[1] + yv + y) * vol.shape[2] + xv + x
    return (keys, score[zv, yloc, xloc].astype('f2'))
def make_predictor():
    import torch
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
    from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
    torch.set_num_threads(4)
    verify(OPTICAL)
    ck = torch.load(MODEL / 'fold_0/checkpoint_final.pth', map_location='cpu', weights_only=False)
    pm = PlansManager(json.loads((MODEL / 'plans.json').read_text()))
    cm = pm.get_configuration('3d_fullres')
    dj = json.loads((MODEL / 'dataset.json').read_text())
    network = nnUNetTrainer.build_network_architecture(cm.network_arch_class_name, cm.network_arch_init_kwargs, cm.network_arch_init_kwargs_req_import, determine_num_input_channels(pm, cm, dj), pm.get_label_manager(dj).num_segmentation_heads, enable_deep_supervision=False)
    network.load_state_dict(ck['network_weights'], strict=True)
    p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, perform_everything_on_device=True, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'), allow_tqdm=False)
    p.manual_initialization(network, pm, cm, [ck['network_weights']], dj, ck['trainer_name'], ck['inference_allowed_mirroring_axes'])
    return p
def work(job):return block(job)
def skeleton(mode):
    volume=np.load(D/'image.npy',mmap_mode='r');nz,ny,nx=volume.shape
    jobs=[((int(x),int(y)),mode) for x,y in json.loads((D/'blocks.json').read_text())]
    with ProcessPoolExecutor(10) as pool: values=list(pool.map(work,jobs))
    keys,val=map(np.concatenate,zip(*values));ix=np.argsort(keys);keys=keys[ix];val=val[ix]
    vi=np.c_[keys%nx,keys//nx%ny,keys//(nx*ny)];xyz=(vi*pitch+origin).astype('f4')
    degree=np.zeros(len(vi),'i4')
    if mode=='medium':
        for dz in [0,1]:
            for dy in [-1,0,1]:
                for dx in [-1,0,1]:
                    offs=dx+nx*(dy+ny*dz)
                    if offs<=0:continue
                    dest=keys+offs;j=np.minimum(len(keys)-1,np.searchsorted(keys,dest))
                    ok=np.flatnonzero((keys[j]==dest)&np.all(np.abs(vi-vi[j])<=1,axis=1))
                    np.add.at(degree,ok,1);np.add.at(degree,j[ok],1)
    tmp=D/(mode+'.pending.npz')
    np.savez(tmp,xyz=xyz,source_key=keys,contrast=val,degree=degree,shape_xyz=[nx,ny,nz])
    tmp.replace(D/(mode+'.npz'))
    print(mode,len(keys),flush=True)

def foreground():
    import torch
    import torch.nn.functional as F
    pred=make_predictor()
    net=pred.network.eval()
    device='cuda' if torch.cuda.is_available() else 'cpu'
    net=net.to(device);torch.backends.cudnn.benchmark=False
    img=np.load(D/'image.npy',mmap_mode='r');sizes=np.array(img.shape)
    patch=np.asarray(pred.configuration_manager.patch_size)
    extent=np.rint(patch*np.array([1.,.613,.613])/pitch[::-1]).astype(int)
    margin=np.array([8,11,11]);core=extent-2*margin
    data=np.load(D/'medium.npz');keys=data['source_key'];nx,ny,nz=data['shape_xyz']
    coords=np.c_[keys//(nx*ny),keys//nx%ny,keys%nx];blocks=coords//core
    shape=(sizes+core-1)//core;bins=np.ravel_multi_index(blocks.T,shape)
    so=np.argsort(bins,kind='stable');bounds=np.r_[0,np.flatnonzero(np.diff(bins[so]))+1,len(so)]
    out=np.lib.format.open_memmap(D/'foreground.pending.npy',mode='w+',dtype='i1',shape=img.shape)
    out[:]=-96;logits=np.empty(len(keys),'f2')
    for j in range(len(bounds)-1):
        ix=so[bounds[j]:bounds[j+1]];k=blocks[ix[0]];start=k*core-margin
        lo=np.maximum(0,start);hi=np.minimum(sizes,start+extent)
        tile=img[tuple(slice(i,h) for i,h in zip(lo,hi))].astype('f4')
        tile=np.pad(tile,np.stack([lo-start,start+extent-hi],1),mode='edge')
        sub=tile[::2,::4,::4];tissue=sub[sub>30];use=tissue if len(tissue)>20 else sub
        tile=np.clip((tile-use.mean())/max(7.,use.std()),-8.,45.)
        def forward(dev):
            with torch.inference_mode(),torch.autocast(dev,dtype=torch.float16 if dev=='cuda' else torch.bfloat16):
                ten=torch.from_numpy(tile)[None,None].to(dev)
                result=net(F.interpolate(ten,size=tuple(patch),mode='trilinear',align_corners=False))
                if isinstance(result,(list,tuple)):result=result[0]
                fg=(result[:,1:2]-result[:,:1]).float()
                return F.interpolate(fg,size=tuple(extent),mode='trilinear',align_corners=False)[0,0].cpu().numpy()
        try:a=forward(device)
        except torch.cuda.OutOfMemoryError:
            device='cpu';net=net.cpu();torch.cuda.empty_cache();a=forward(device)
            print('continued on CPU at',j,flush=True)
        pts=(coords[ix]-start).T;logits[ix]=a[tuple(pts)]
        v0=k*core;v1=np.minimum(v0+core,sizes)
        sl=tuple(slice(a,b) for a,b in zip(margin,margin+v1-v0))
        out[tuple(slice(a,b) for a,b in zip(v0,v1))]=np.clip(np.rint(a[sl]*8),-120,120).astype('i1')
        if j%200==0:print('foreground',j,len(bounds)-1,device,flush=True)
    out.flush();(D/'foreground.pending.npy').rename(D/'foreground.npy')
    np.save(D/'logit.npy',logits)
    (D/'foreground.json').write_text(json.dumps(dict(model=str(MODEL),sha256=EXPECTED,patch_zyx=patch.tolist(),extent_zyx=extent.tolist(),pitch_um_xyz=pitch.tolist(),n_patches=len(bounds)-1,points=len(keys),end_device=device),indent=2))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('stage', choices=['medium','foreground','medial'])
    parser.add_argument('folder')
    stage=parser.parse_args().stage
    if stage=='foreground':foreground()
    else:skeleton(stage)
