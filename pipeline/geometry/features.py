from common import *
def main():
    graph=np.load(D/'graph.npz');routes=np.load(D/'routes.npz');ids=routes['ids'];gd=routes['dist']
    key=graph['key'];xyz=unpack(key);pos=xyz*GRID;seeds=graph['seeds'];arc=graph['route'];count=graph['count']
    image=np.load(D/'image_2um.npy',mmap_mode='r')
    def sample(ix):
        ix=np.clip(ix,0,SHAPE-1);return np.log1p(image[ix[...,2],ix[...,1],ix[...,0]].astype('f'))/np.log(256)
    output=None
    for start in range(0,len(pos),12000):
        sl=slice(start,start+12000);v=ids[sl];valid=v>=0;p=pos[sl];ix=xyz[sl]
        delta=seeds[np.maximum(v,0)]-p[:,None];d=np.linalg.norm(delta,axis=2);h=delta/np.maximum(d[:,:,None],.1)
        dist=gd[sl];arc2=np.full(v.shape,np.inf,'f');arc2[:,:4]=arc[sl]
        ad=np.where(valid,d,np.inf).min(1)[:,None];gmin=np.minimum(np.where(valid,dist,np.inf).min(1)[:,None],1200)
        def length(x):return np.log1p(np.clip(x,0,1500))/7.
        def shared(x):return np.broadcast_to(x[:,None],v.shape)
        shell=[sample(ix + off) for off in [[2,0,0],[-2,0,0],[0,2,0],[0,-2,0],[0,0,2],[0,0,-2]]]
        vals=[length(d),length(d-ad),length(arc2),np.isfinite(arc2),length(dist),np.isfinite(dist),length(np.maximum(0,dist-gmin)),
              np.minimum(6,dist/np.maximum(d,1))/6, h[:,:,0],h[:,:,1],h[:,:,2],
              shared(np.log1p(count[sl])/4),shared(sample(ix)),shared(np.mean(shell,axis=0)),shared(np.max(shell,axis=0))]
        for offset in (2,5,-2):
            vals.append(sample(np.rint(ix[:,None]+offset*h).astype(int)))
        arr=np.stack(vals,axis=2).astype('f2');arr[~valid]=0
        if output is None:
            output=np.lib.format.open_memmap(D/'features.npy',mode='w+',dtype='f2',shape=(*ids.shape,arr.shape[-1]))
        output[sl]=arr
    output.flush();print(output.shape,flush=True)
if __name__=='__main__':main()
