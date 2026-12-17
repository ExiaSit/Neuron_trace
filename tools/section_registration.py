"""Register cell crops using the original four-depth NCC and absolute native coordinates."""
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
import os

import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.ndimage._filters import _gaussian_kernel1d

DXY = np.array([(x, y) for x in range(-3, 4) for y in range(-3, 4)])
# Limit the per-process GPU working set to one cell plane.
_device_lock = Lock()
_disabled = False
_gpu = None

_KERNEL = r"""
extern "C" __global__ void gaussian(const float *src, float *out, int h, int w,
                                    int axis, const double *weights, int radius) {
    long long i=(long long)blockIdx.x*blockDim.x+threadIdx.x;
    if (i >= (long long)h*w) return;
    int n=axis==0?h:w, stride=axis==0?w:1, p=(i/stride)%n;
    double sum=(double)src[i]*weights[radius];
    for (int k=radius; k>=1; --k) {
        int a=((p-k)%(2*n)+2*n)%(2*n), b=(p+k)%(2*n);
        if (a>=n) a=2*n-1-a;
        if (b>=n) b=2*n-1-b;
        sum+=((double)src[i+(a-p)*stride]+(double)src[i+(b-p)*stride])*weights[radius-k];
    }
    out[i]=(float)sum;
}
extern "C" __global__ void samples(const float *img, int w, const double *pts,
                                   int n, float *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=49*n) return;
    int d=i/n, p=i%n;
    double y=pts[2*p]+(d%7-3), x=pts[2*p+1]+(d/7-3);
    int iy=(int)floor(y), ix=(int)floor(x);
    double wy=1-(y-iy), wx=1-(x-ix);
    const float *s=img+(long long)iy*w+ix;
    out[i]=(float)(((double)s[0]*wy*wx+(double)s[1]*wy*(1-wx))+
                   (double)s[w]*(1-wy)*wx+(double)s[w+1]*(1-wy)*(1-wx));
}
"""

def gpu_samples(patch, sigma, points):
    global _gpu
    import cupy as cp
    if _gpu is None:
        _gpu = cp.RawModule(code=_KERNEL, options=('--fmad=false',))
    # Don't retain cell-sized buffers in a process-global device memory pool.
    with cp.cuda.using_allocator(None):
        current = cp.asarray(patch)
        h, w = patch.shape
        block = (256,)
        for axis, s in enumerate(sigma):
            if s <= 1e-15:
                continue
            radius = int(4*s+.5)
            weights = cp.asarray(_gaussian_kernel1d(s, 0, radius))
            filtered = cp.empty_like(current)
            _gpu.get_function('gaussian')(((patch.size+255)//256,), block,
                (current, filtered, np.int32(h), np.int32(w), np.int32(axis), weights, np.int32(radius)))
            current = filtered
        xy = cp.asarray(np.ascontiguousarray(points))
        result = cp.empty((49, len(points)), dtype=cp.float32)
        _gpu.get_function('samples')(((result.size+255)//256,), block,
            (current, np.int32(w), xy, np.int32(len(points)), result))
        return result.get()

def sampled(patch, sigma, points, backend):
    global _disabled
    if backend != 'cpu':
        with _device_lock:
            if not _disabled or backend == 'gpu':
                try:
                    return gpu_samples(patch, sigma, points)
                except Exception as exc:
                    if backend == 'gpu':
                        raise
                    _disabled = True
                    print(f'Registration CUDA unavailable, continuing on CPU: {exc}', flush=True)
    smooth = gaussian_filter(patch, sigma)
    return (map_coordinates(smooth, (points+d[::-1]).T, order=1, prefilter=False) for d in DXY)

from contextlib import nullcontext

def plan(row, z, height, width, clock=None):
    with (clock.span(clock.read_key(row['image'])) if clock else nullcontext()), tifffile.TiffFile(row['image']) as tif:
        image = tif.pages[z].asarray()
    rng = np.random.default_rng([int(row['id']), z, 261127])
    pos = np.column_stack([rng.integers(3, n-3, 5800) for n in image.shape])
    scale = np.asarray(row['scale'])[1::-1]
    expected = (pos+.5)*scale + np.asarray(row['nominal_offset'])[1::-1]-.5
    inside = np.all((expected>=5) & (expected<np.array([height,width])-6), axis=1)
    if inside.sum() < 400:
        return None
    pos, expected = pos[inside], expected[inside]
    low = np.floor(expected.min(axis=0)).astype(int)-4
    high = np.ceil(expected.max(axis=0)).astype(int)+5
    val = image[pos[:,0],pos[:,1]].astype(float)
    val -= val.mean()
    val /= max(1e-8,np.linalg.norm(val))
    return low, high, (scale-1)/2, expected-low, val

REGISTRATION_VERSION = 'signal_planes_v2'


def signal_planes(row, section, clock=None):
    """Select on the crop alone, before observing any matching scores."""
    depth = row['shape_zyx'][0]
    scale = row['scale'][2]
    zs = np.arange(depth)
    world = (zs + .5) * scale + row['nominal_offset'][2] - .5
    valid = zs[(world >= 0) & (world < section['shape_xyz'][2] - 1)]
    if len(valid) < 4:
        return (), {}
    # Stratify over the full valid crop. Pool reads for common depths across cells.
    candidates = np.unique(np.rint(np.linspace(valid[0], valid[-1], min(len(valid), 17))).astype(int))
    signal = {}
    with (clock.span(clock.read_key(row['image'])) if clock else nullcontext()), tifffile.TiffFile(row['image']) as tif:
        def measure(z):
            sample = tif.pages[z].asarray()[3:-3:3, 3:-3:3]
            signal[int(z)] = float(sample.std()) if sample.size else 0.
        for z in candidates:
            measure(int(z))
        if sum(s >= 1. for s in signal.values()) < 4:
            seed = int(row['seed_local_xyz'][2])
            for z in range(max(int(valid[0]),seed-12),min(int(valid[-1]),seed+12)+1,3):
                if z not in signal:
                    measure(z)
    chosen = []
    for z in sorted(signal, key=lambda z: (-signal[z], z)):
        if signal[z] < 1.:
            break
        # The two partitions must not share interpolated native planes.
        if all(abs(z - x) * scale >= 2 for x in chosen):
            chosen.append(z)
        if len(chosen) == 4:
            zs = sorted(chosen)
            return tuple(zs[::2] + zs[1::2]), signal
    return (), signal


def adaptive_align(doc, entries, sec, channel, backend='auto', clock=None):
    """Independent fit/held-out depths per crop; leave unsupported cases for PBD."""
    with ThreadPoolExecutor(4) as workers:
        selected = list(workers.map(lambda r: signal_planes(r, sec, clock), entries))
    assignments = {r['id']: planes for r,(planes,_) in zip(entries,selected) if planes}
    rows = [r for r in entries if r['id'] in assignments]
    checks = {v['id']:v for v in align(doc,rows,sec,channel,assignments,backend,clock)} if rows else {}
    result = []
    for r,(planes,signal) in zip(entries,selected):
        if planes:
            item = checks[r['id']]
        else:
            item = dict(id=r['id'], document=doc, registration_status='review',
                        nominal_offset=r['nominal_offset'], fitted_offset=r['nominal_offset'],
                        review_reason='insufficient independent signal planes')
        item.update(planes=list(planes), registration_version=REGISTRATION_VERSION,
                    plane_std={str(z): round(s,5) for z,s in signal.items()})
        result.append(item)
    return result


def align(doc, entries, sec, channel, planes, backend='auto', clock=None):
    if backend not in ('cpu','auto','gpu'):
        raise ValueError(backend)
    width, height, depth = sec['shape_xyz']
    per_row = isinstance(planes, dict)
    selection = planes if per_row else {e['id']:planes for e in entries}
    scores = {e['id']:{} for e in entries}
    levels = sorted(set(z for group in selection.values() for z in group))
    total_bytes = 0
    with clock.span(clock.read_key(sec['v3draw'])) if clock else nullcontext():
        stream = open(sec['v3draw'],'rb',buffering=0)
    with stream, ThreadPoolExecutor(8) as workers:
        for z in levels:
            active = [r for r in entries if z in selection[r['id']]]
            def make_plan(e):
                with clock.span('process') if clock else nullcontext():
                    return plan(e,z,height,width,clock)
            groups = {}
            for row, p in zip(active, workers.map(make_plan,active)):
                if p is None:
                    scores[row['id']][z] = np.zeros(49)
                    continue
                wz = round((z+.5)*row['scale'][2]+row['nominal_offset'][2]-.5,8)
                groups.setdefault(wz,[]).append((row['id'],p))
            # Merge requested Y strips per native Z before I/O, including shared interpolation planes.
            needed = {}
            for wz, items in groups.items():
                zi = int(np.floor(wz))
                for level in ([zi] if wz-zi<1e-7 else [zi,zi+1]):
                    needed.setdefault(level,[]).extend((p[0][0],p[1][0]) for _,p in items)
            strips = {}
            for level, ranges in needed.items():
                bands = []
                for a,b in sorted(ranges):
                    if bands and a<=bands[-1][1]:
                        bands[-1][1] = max(bands[-1][1], b)
                    else:
                        bands.append([a,b])
                strips[level] = []
                for a,b in bands:
                    size = int((b-a)*width)
                    offset = 43+((channel*depth+level)*height+a)*width
                    data = (clock.pread(sec['v3draw'],stream.fileno(),size,int(offset)) if clock
                            else os.pread(stream.fileno(),size,int(offset)))
                    if len(data)!=size:
                        raise EOFError(sec['v3draw'])
                    strips[level].append((a,b,np.frombuffer(data,'u1').reshape(-1,width)))
                    total_bytes += size
            def score(item):
                cid,p,wz = item
                low,high,sigma,points,val = p
                def crop(level):
                    for a,b,band in strips[level]:
                        if a<=low[0] and b>=high[0]:
                            return band[low[0]-a:high[0]-a,low[1]:high[1]].astype('f4')
                    raise ValueError('Missing registered strip')
                zi = int(np.floor(wz))
                frac = wz-zi
                patch = crop(zi)
                if frac>=1e-7:
                    patch = (1-frac)*patch+frac*crop(zi+1)
                result = []
                for v in sampled(patch,sigma,points,backend):
                    v = v.astype(float)
                    v -= v.mean()
                    result.append(v@val/max(1e-8,np.linalg.norm(v)))
                return cid,np.array(result)
            jobs = [(cid,p,wz) for wz,items in groups.items() for cid,p in items]
            for cid,result in workers.map(clock.timed('process')(score) if clock else score,jobs):
                scores[cid][z] = np.asarray(result)
    out = []
    for e in entries:
        cid = e['id']
        values = np.stack([scores[cid][z] for z in selection[cid]])
        fit, held = values[:2].mean(axis=0), values[2:].mean(axis=0)
        fi,hi = fit.argmax(),held.argmax()
        delta = DXY[fi]
        distance = float(np.linalg.norm((DXY[hi]-delta)*np.asarray(sec['spacing_xyz'])[:2]))
        offset = e['nominal_offset']
        ok = held[fi] >= .80 and distance <= .65
        if per_row:
            ok = ok and fit[fi] >= .80 and np.all(values[:,fi] > 0)
        out.append(dict(id=cid,document=doc,fit_ncc=float(fit[fi]),heldout_ncc=float(held[fi]),
                        heldout_shift_difference_um=distance,nominal_offset=offset,
                        fit_xy_shift_native=delta.tolist(),fitted_offset=(offset+np.r_[delta,0]).tolist(),
                        registration_status='verified' if ok else 'review'))
        if per_row:
            out[-1]['plane_ncc'] = values[:,fi].tolist()
    print(f'Registration {doc}: {len(entries)} crops, {total_bytes} native bytes, backend={backend}, CUDA fallback={_disabled}',flush=True)
    return out
