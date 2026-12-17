"""Read row bands once per native plane and copy the selected 16-bit channel to scalar HDF5 tiles."""
import os,struct
from collections import defaultdict
import h5py,numpy as np
def header(source):
 with open(source,'rb') as f:b=f.read(43)
 if len(b)!=43 or b[:24]!=b'raw_image_stack_by_hpeng' or b[24:25] not in (b'L',b'B'):
  raise ValueError(f'Invalid Vaa3D raw-volume header: {source}')
 order='<' if b[24:25]==b'L' else '>'
 depth,nx,ny,nz,nc=struct.unpack(order+'H4I',b[25:])
 if depth not in (1,2,4) or os.stat(source).st_size!=43+depth*nx*ny*nz*nc:
  raise ValueError(f'Volume length disagrees with its header: {source}')
 return depth,nx,ny,nz,nc,order
from pipeline.io_clock import IOClock
def write(source,output,shape,channel,boxes,tile=512):
 with IOClock('roi') as clock:
  return _write(source,output,shape,channel,boxes,tile,clock)
def _write(source,output,shape,channel,boxes,tile,clock):
 depth,dx,dy,dz,nc,order=header(source)
 if depth!=2 or (dx,dy,dz)!=tuple(shape) or not 0<=channel<nc:
  raise ValueError('Expected the registered native 16-bit scene and channel')
 nx,ny,nz=map(int,shape);stride=2*nx*ny;fd=clock.open_fd(source)
 try:
  with h5py.File(output,'w') as f:
   level=f.create_group('0/0');level.attrs['levelRes']=[nx,ny,nz];rows=defaultdict(list)
   for y in range(0,ny,tile):
    for x in range(0,nx,tile):
     x1=min(x+tile,nx);y1=min(y+tile,ny)
     if not any(lo[0]<x1 and lo[1]<y1 and hi[0]>x and hi[1]>y for lo,hi in boxes):continue
     ds=level.create_dataset(f'{x}_{y}',shape=(nz,y1-y,x1-x),chunks=(1,y1-y,x1-x),dtype='<u2')
     ds.attrs['levelMinPt']=[x,y,0];ds.attrs['levelMaxPt']=[x1,y1,nz];rows[y].append((x,x1,ds))
   if not rows:raise ValueError('No native area covers the registered cells')
   bands=[]
   for y in sorted(rows):
    high=min(y+tile,ny)
    if bands and y==bands[-1][1] and 2*nx*(high-bands[-1][0])<=64*1024**2:
     bands[-1][1]=high
    else:bands.append([y,high])
   for z in range(nz):
    for low,high in bands:
     h=high-low;offset=43+(channel*nz+z)*stride+2*nx*low
     buf=clock.pread(source,fd,2*h*nx,offset)
     if len(buf)!=2*h*nx:raise IOError('Native 16-bit row band ended early')
     with clock.span('process'):band=np.frombuffer(buf,dtype=order+'u2').reshape(h,nx)
     for y in range(low,high,tile):
      sub=band[y-low:min(y+tile,high)-low]
      for x,x1,ds in rows[y]:
       with clock.span('local_write'):ds[z]=sub[:,x:x1]
   with clock.span('local_write'):f.flush()
   f.attrs['source_path']=str(source);f.attrs['source_channel_zero_based']=channel;f.attrs['source_byte_order']=order
 finally:os.close(fd)

def verify_written_roi(source, cached, channel):
 """Compare native bytes with scalar H5 values across independent tiles and Z planes."""
 depth,nx,ny,nz,nc,order=header(source)
 if depth!=2 or not 0<=channel<nc:
  raise ValueError('Expected a native U16 reference channel')
 counts=0;nonzero=0
 with open(source,'rb',buffering=0) as raw,h5py.File(cached,'r') as reference:
  if reference.attrs['source_channel_zero_based']!=channel or list(reference['0/0'].attrs['levelRes'])!=[nx,ny,nz]:
   raise ValueError('Cached ROI dimensions or channel differ from the source')
  datasets=list(reference['0/0'].values())
  for k,index in enumerate(np.unique(np.linspace(0,len(datasets)-1,min(12,len(datasets)),dtype=int))):
   ds=datasets[index];x,y,_=map(int,ds.attrs['levelMinPt']);_,height,width=ds.shape
   for depth_index in (0,(37*(k+1)+nz//3)%nz,nz-1):
    iy=height//2;ix=width//3;count=min(128,width-ix)
    raw.seek(43+2*((channel*nz+depth_index)*nx*ny+(y+iy)*nx+x+ix))
    observed=np.frombuffer(raw.read(2*count),dtype=order+'u2')
    stored=ds[depth_index,iy,ix:ix+count]
    if not np.array_equal(observed,stored):
     raise ValueError(f'Cached native values differ at {(x+ix,y+iy,depth_index)}')
    counts+=count;nonzero+=int(np.count_nonzero(observed))
 return dict(source=str(source),cached=str(cached),source_byte_order=order,channel=int(channel),compared_voxels=counts,nonzero_voxels=nonzero,identical=True)
