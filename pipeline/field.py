from pathlib import Path
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cv2
from pipeline.io_clock import IOClock
from tools.strict_app2_section import read as READ, save, sha
def byte_field(sec):
    with IOClock('field') as clock:
        return _byte_field(sec, clock)
def _byte_field(sec, clock):
    g = np.load(sec / 'graph/graph.npz')
    geom = READ(sec / 'graph/geometry.json')
    meta = READ(sec / 'input/section.json')
    pitch = np.array(meta['spacing_xyz'])
    shape = np.array(geom['shape_xyz'])
    dims = np.array(meta['shape_xyz'])
    width, height, depth = map(int, dims)
    pts = np.rint(g['xyz_um'] / 2.0).astype(int)
    halo = 8
    path = sec / 'model/image_2um.npy'
    raw = Path(meta['v3draw'])
    tmp = path.with_suffix('.partial.npy')
    vol = np.lib.format.open_memmap(tmp, mode='w+', shape=tuple(shape[::-1]), dtype='u1')
    xi = np.rint(np.arange(shape[0]) * 2 / pitch[0]).astype(int).clip(0, width - 1)
    yi = np.rint(np.arange(shape[1]) * 2 / pitch[1]).astype(int).clip(0, height - 1)
    lo = [shape[1]] * shape[2]
    hi = [-1] * shape[2]
    for z in np.unique(pts[:, 2]):
        y = pts[pts[:, 2] == z, 1]
        miny = max(0, int(y.min()) - halo)
        maxy = min(shape[1] - 1, int(y.max()) + halo)
        for iz in range(max(0, z - halo), min(shape[2], z + halo + 1)):
            lo[iz] = min(lo[iz], miny)
            hi[iz] = max(hi[iz], maxy)
    fd = clock.open_fd(raw)
    kernel = np.ones((5, 5), 'u1')
    cv2.setNumThreads(1)

    @clock.timed('process')
    def plane(zbin):
        if hi[zbin] < lo[zbin]:
            return
        a, b = (lo[zbin], hi[zbin] + 1)
        y0 = max(0, yi[a] - 2)
        y1 = min(height, yi[b - 1] + 3)
        depths = np.flatnonzero(np.floor(np.arange(depth) * pitch[2] / 2 + 0.5).astype(int) == zbin)
        for z in depths:
            length = (y1 - y0) * width
            buf = clock.pread(raw, fd, length, 43 + ((z + meta.get('channel', 0) * depth) * height + y0) * width)
            if len(buf) != length:
                raise EOFError(str(raw))
            data = np.frombuffer(buf, 'u1').reshape(y1 - y0, width)
            slab = cv2.dilate(data, kernel)[np.ix_(yi[a:b] - y0, xi)]
            with clock.span('field_update'):
                np.maximum(vol[zbin, a:b], slab, out=vol[zbin, a:b])
    with ThreadPoolExecutor(3) as ex:
        list(ex.map(plane, range(shape[2])))
    os.close(fd)
    with clock.span('local_write'):
        vol.flush()
    del vol
    tmp.replace(path)
    save(sec / 'model/image_2um.json', dict(shape_xyz=shape.tolist(), native_spacing_um_xyz=pitch.tolist(), input=str(raw), grid_pitch_um=2.0, halo=halo, domain='all graph vertices and candidate sampling offsets; full X, bounded Z/Y strips', source_stat=[raw.stat().st_size, raw.stat().st_mtime_ns], graph_sha256=sha(sec / 'graph/graph.npz')))
