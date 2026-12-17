"""Verify the acquisition -> native PBD -> actual 1-um TIFF transform on independent physical measurements."""
from pathlib import Path
import numpy as np,tifffile
from scipy.ndimage import gaussian_filter,map_coordinates
from v3dpy.loaders import PBD

def verify(info, record, row, fit_xyz):
 import struct
 seed=np.array(record['seed_local_xyz']);scale=np.array(record['scale']);off=np.asarray(fit_xyz,int)
 source=Path(row['source'])
 crop=PBD().load(str(source));channel=info.get('channel',0)
 if crop.ndim==4:
  if channel>=len(crop):return None
  native=crop[channel]
  combined=crop.sum(0,dtype='f4') if len(crop)>1 else native
 else:native=combined=crop
 nx,ny,nz=info['shape_xyz'];xmax,ymax,zmax=native.shape[::-1]
 image=np.memmap(info['v3draw'],mode='r',dtype='u1',offset=43+nx*ny*nz*channel,shape=(nz,ny,nx))
 y0,x0=(np.array([ymax,xmax])*.18).astype(int);y1,x1=(np.array([ymax,xmax])*.82).astype(int)
 # Test fitted and nominal translations on the same native image, not just the metadata origin.
 candidates=[]
 for xyz in dict.fromkeys((tuple(off),tuple(record.get('nominal_offset',off)))):
  off=np.asarray(xyz,int)
  yy=np.arange(max(y0,-off[1]+1),min(y1,ny-off[1]-1),7);xx=np.arange(max(x0,-off[0]+1),min(x1,nx-off[0]-1),7)
  if min(len(yy),len(xx))<10:continue
  native_evidence=[]
  for z in np.unique(np.rint(np.linspace(.10,.91,8)*(zmax-1)).astype(int)):
   k=z+off[2]
   if not 0<=k<nz:continue
   a=native[z][np.ix_(yy,xx)];b=image[k][np.ix_(yy+off[1],xx+off[0])]
   if a.std()<1:continue
   exact=float(np.mean(a==b));native_evidence.append(dict(z=int(z),native_equal=exact,signal_std=float(a.std())))
  passed=len(native_evidence)>=4 and min(g['native_equal'] for g in native_evidence)>=.999
  candidates.append(dict(offset=off.tolist(),native=native_evidence,passed=passed))
 winners=[v for v in candidates if v['passed']]
 if len(winners)!=1:
  return dict(status='ambiguous native origin' if winners else 'native pixels differ',candidates=candidates)
 off=np.array(winners[0]['offset']);native_evidence=winners[0]['native']
 # Independently check sampling from the native crop into the archived TIFF, including subvoxel Z and the XY filter.
 tiff_evidence=[];sh=np.array(record['shape_zyx']); sigma=np.maximum(0,(scale-1)/2)[::-1]
 with tifffile.TiffFile(record['image']) as f:
  for z in np.unique(np.rint(np.linspace(.08,.92,25)*(sh[0]-1)).astype(int)):
   cz=(z+.5)*scale[2]-.5;pad=int(np.ceil(4*sigma[0]))+2;line=int(np.floor(cz))
   lo=max(0,line-pad);hi=min(zmax,line+pad+2)
   smooth=gaussian_filter(combined[lo:hi].astype('f4'),sigma,mode='mirror')
   ys=np.arange(3,sh[1]-3,3);xs=np.arange(3,sh[2]-3,3)
   y,x=np.meshgrid(ys,xs,indexing='ij')
   obs=f.pages[z].asarray()[np.ix_(ys,xs)];sd=float(obs.std())
   if sd<2:continue
   corr=[]
   # Include neighboring native coordinates in all three axes as spatial controls.
   directions=[(0,0,0),(-1,0,0),(1,0,0),(0,-1,0),(0,1,0),(0,0,-1),(0,0,1)]
   for dx,dy,dz in directions:
    pred=map_coordinates(smooth,[np.full(y.shape,cz-lo+dz),(y+.5)*scale[1]-.5+dy,(x+.5)*scale[0]-.5+dx],order=1,mode='mirror')
    corr.append(float(np.corrcoef(pred.ravel(),obs.ravel())[0,1]))
   if np.isfinite(corr).all():tiff_evidence.append(dict(z=int(z),correlation=corr[0],controls=corr,observed_std=sd))
 ok=False
 if len(tiff_evidence)>=4:
  scores=np.asarray([v['controls'] for v in tiff_evidence])
  fit,held=scores[::2].mean(0),scores[1::2].mean(0)
  # Original deployment uses held-out NCC >= .80. Require the specified native origin to be
  # the highest-NCC alignment on BOTH independent partitions, and native PBD equality above.
  ok=bool(fit[0]>=.80 and held[0]>=.80 and fit.argmax()==0 and held.argmax()==0)
 return dict(status='verified' if ok else 'TIFF resampling unverified',native=native_evidence,tiff=tiff_evidence,offset=off.tolist(),source_pbd=str(source),candidates=candidates)
