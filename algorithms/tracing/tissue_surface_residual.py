"""Audit surviving surface attachments against matched native 16-bit optical sections."""
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from scipy.stats import spearmanr

from .soma_root_topology import tree_index
from .tissue_surface import BAND_UM, MIN_RUN_UM, MIN_SEED_DISTANCE_UM, MAX_GAP_SUPPORT

VERSION = "p115-tissue-surface-v2"
SHORT_GAP_UM = 8.


class LocalSheet:
    """Recover an isolated missing patch only inside a measured, locally verified sheet."""
    def __init__(self, surface):
        self.surface = surface
        self.tile = lru_cache(None)(self._tile)

    def _tile(self, ix, iy):
        s = self.surface
        original = s.tile(ix,iy)
        if np.isfinite(original).all():
            return original
        x,y = np.array([ix,iy])*s.step
        dx,dy = s.step
        if x<dx or y<dy or x+dx>=s.vol.shape[2] or y+dy>=s.vol.shape[1]:
            return original
        # The tissue interior can remain brighter than the surface over a soma
        # or vessel. Find the exterior-to-tissue transition independently in
        # four disjoint quadrants, then verify its depth against nearby measured faces.
        patch = s.vol[:,y-dy:y+dy+1:max(1,dy//4),x-dx:x+dx+1:max(1,dx//4)]
        off = np.array([(x,y) for x in range(-3,4) for y in range(-3,4) if 0<x*x+y*y<=10])
        adjacent = np.array([s.tile(ix+u,iy+v) for u,v in off])
        result = original.copy()
        for side in np.flatnonzero(~np.isfinite(original)):
            if np.isfinite(adjacent[:,side]).sum()<3:
                continue
            half_y,half_x = np.array(patch.shape[1:])//2
            estimates = []
            for ys in (slice(0,half_y),slice(half_y+1,None)):
                for xs in (slice(0,half_x),slice(half_x+1,None)):
                    prof = np.median(patch[:,ys,xs],axis=(1,2))
                    depth = self.onset(prof[::-1] if side else prof,s.pitch[2])
                    estimates.append(len(prof)-1-depth if side else depth)
            if not np.isfinite(estimates).all() or np.ptp(estimates)*s.pitch[2]>3.:
                continue
            measured = np.median(estimates)
            anchored = abs(adjacent[:,side]-measured)*s.pitch[2]<=3.
            if anchored.sum()>=3 and np.linalg.matrix_rank(off[anchored]-off[anchored][0])==2:
                result[side] = measured
        return result

    @staticmethod
    def onset(profile,dz):
        prof = gaussian_filter1d(profile.astype(float),max(.5,.8/dz))
        span = max(3,int(round(9/dz)))
        if len(prof)<3*span:
            return np.nan
        exterior = np.median(prof[:span])
        relative = prof-exterior
        dynamic = np.percentile(relative,97)
        if dynamic<=max(2.,.5*exterior):
            return np.nan
        entries = np.flatnonzero(relative>.24*dynamic)
        if not len(entries):
            return np.nan
        e = entries[0]
        if e<span or e+2*span>=len(prof):
            return np.nan
        region = np.arange(max(span,e-span//2),e+span//2+1)
        derivative = np.gradient(prof)
        k = int(region[np.argmax(derivative[region])])
        if (np.median(relative[k-span:k-span//2])>.18*dynamic
                or derivative[k]/dz<.08*dynamic
                or np.median(relative[k+span//2:k+span])<.18*dynamic):
            return np.nan
        # The outer face follows the first sharp rise, not a later deep intensity maximum.
        return k+1.5/dz

    def depths(self,xy):
        # Use the same four-patch interpolation and agreement rule as stage one.
        from .tissue_surface import BrightSurface
        return BrightSurface.depths(self,xy)

    @property
    def step(self):
        return self.surface.step

    @property
    def pitch(self):
        return self.surface.pitch


class NativeEvidence:
    """Read bounded native H5 tiles and check the crop-to-acquisition map against local raw data."""
    def __init__(self, info, row, surface):
        self.info = info
        self.surface = surface
        self.scale = np.asarray(row['scale'])
        self.offset = np.asarray(row['offset'])
        self.pitch = np.asarray(info['native_pitch_um_xyz'])
        self.shape = np.asarray(info['native_shape_xyz'])
        self.valid_grid = np.allclose(self.scale*self.pitch,surface.pitch)
        self.checked = []

    def registered(self, data, origin):
        # Pearson on ranks tolerates the acquisition's 16-bit to crop 8-bit intensity conversion.
        high = origin+np.array(data.shape[::-1])-1
        start = np.maximum(0,np.ceil((origin+.5-self.offset)/self.scale-.5).astype(int))
        end = np.minimum(np.array(self.surface.vol.shape[::-1])-1,np.floor((high+.5-self.offset)/self.scale-.5).astype(int))
        if np.any(end<=start):
            return 0.
        axes = [np.unique(np.linspace(l,h,min(17,h-l+1)).astype(int)) for l,h in zip(start,end)]
        x,y,z = np.meshgrid(*axes,indexing='ij')
        local = np.stack((x.ravel(),y.ravel(),z.ravel()),axis=1)
        native = (local+.5)*self.scale+self.offset-.5-origin
        n = map_coordinates(data,native[:,::-1].T,order=1,mode='nearest')
        raw = self.surface.vol[local[:,2],local[:,1],local[:,0]]
        if len(n)<64 or np.ptp(raw)==0 or np.ptp(n)==0:
            return 0.
        return float(spearmanr(raw,n).statistic)

    def support(self, xyz, tangent):
        result = np.full(len(xyz),np.nan)
        for ii, smooth, pos in self.registered_blocks(xyz, [9.,9.,5.]):
            result[ii] = native_ridge(smooth,pos,tangent[ii],self.pitch)
        return result

    def registered_blocks(self, xyz, margin_um):
        """Yield local native H5 blocks and their sample indices after spatial validation."""
        if not self.valid_grid or not len(xyz):
            return
        indexed = self.info.get('io', {}).get('mode') == 'archive_tile_views'
        if not Path(self.info['h5']).is_file():
            if indexed:
                raise FileNotFoundError(self.info['h5'])
            return
        native = (xyz+.5)*self.scale+self.offset-.5
        # Keep disjoint tissue faces and distant arms in separate raw blocks.
        group, inv = np.unique(np.floor(native*self.pitch/[80,80,16]).astype(int),axis=0,return_inverse=True)
        with ExitStack() as handles:
            f = handles.enter_context(h5py.File(self.info['h5'], 'r'))
            group_name=self.info['h5_group']
            if group_name not in f:
                if indexed:
                    raise ValueError('Missing native tile index')
                return
            tiles = f[group_name]
            if indexed:
                get_tile, sources = archive_tiles(self.info, tiles, handles)
            else:
                get_tile = lambda ds: ds
                sources = [(ds, np.asarray(ds.attrs['levelMinPt'],int), np.asarray(ds.attrs['levelMaxPt'],int)) for ds in tiles.values()]
            margin = np.ceil(np.asarray(margin_um)/self.pitch).astype(int)
            for g in range(len(group)):
                ii = np.flatnonzero(inv==g)
                pos = native[ii]
                lo = np.maximum(0,np.floor(pos.min(0)).astype(int)-margin)
                hi = np.minimum(self.shape,np.ceil(pos.max(0)).astype(int)+margin+1)
                if np.any(hi<=lo):
                    continue
                shape = tuple((hi-lo)[::-1])
                raw = np.zeros(shape,np.float32)
                covered = np.zeros(shape,bool)
                for ds,p0,p1 in sources:
                    low = np.maximum(lo,p0)
                    high = np.minimum(hi,p1)
                    if np.any(low>=high):
                        continue
                    dest = tuple(slice(a,b) for a,b in zip((low-lo)[::-1],(high-lo)[::-1]))
                    source = tuple(slice(a,b) for a,b in zip((low-p0)[::-1],(high-p0)[::-1]))
                    values = get_tile(ds)[source]
                    if values.ndim == 4:
                        values = values[..., self.info['selected_native_channel']]
                    raw[dest] = values
                    covered[dest] = True
                if not covered.all():
                    self.checked.append(dict(lo=lo.tolist(),hi=hi.tolist(),status='missing_native_voxels'))
                    continue
                # Smooth in physical units to suppress isolated hot pixels, keeping the native XY grid.
                smooth = gaussian_filter(raw,(.5/self.pitch)[::-1])
                corr = self.registered(smooth,lo)
                self.checked.append(dict(lo=lo.tolist(),hi=hi.tolist(),spearman=corr if np.isfinite(corr) else None))
                if not np.isfinite(corr) or corr<.65:
                    continue
                yield ii, smooth, pos-lo


def archive_tiles(info, group, handles):
    """Open one read-only archive and resolve only datasets intersecting requested native patches."""
    path = Path(info['source_h5']).resolve(strict=True)
    def check_source():
        stat = path.stat()
        if (stat.st_size, stat.st_mtime_ns) != (info['io']['source_size'], info['io']['source_mtime_ns']):
            raise OSError(f'Native archive changed after pooling: {path}')
    check_source()
    archive = handles.enter_context(h5py.File(path, 'r'))
    handles.callback(check_source)
    boxes = info['selected_tile_boxes']
    nz = info['native_shape_xyz'][2]
    if set(group) != {str(i) for i in range(len(boxes))}:
        raise ValueError('Incomplete native tile index')
    # Keep HDF5 iteration order, including for input datasets with overlapping bounds.
    sources = []
    for key in group:
        x,y,xx,yy = boxes[int(key)]
        sources.append((key, np.array([x,y,0]), np.array([xx,yy,nz])))
    @lru_cache(None)
    def get_tile(key):
        link = group.get(key, getlink=True)
        if not isinstance(link, h5py.ExternalLink) or link.filename != str(path):
            raise ValueError(f'Unexpected native archive for tile {key}')
        ds = archive[link.path]
        x,y,xx,yy = boxes[int(key)]
        if (tuple(ds.attrs['levelMinPt']) != (x,y,0) or tuple(ds.attrs['levelMaxPt']) != (xx,yy,nz)
                or ds.shape != (nz,yy-y,xx-x) or ds.dtype != np.dtype('<u2')):
            raise ValueError(f'Native tile geometry changed: {key}')
        return ds
    return get_tile, sources


def native_ridge(volume,pos,tangent,pitch):
    """Give a displaced fiber in any of five individual depth planes the benefit of the doubt."""
    normal = np.column_stack((-tangent[:,1],tangent[:,0]))
    normal /= np.maximum(1e-12,np.linalg.norm(normal,axis=1,keepdims=True))
    offsets = np.array([-5.,-4.,-3.,-1.5,-.75,0.,.75,1.5,3.,4.,5.])
    q = np.broadcast_to(pos[:,None,:],(len(pos),len(offsets),3)).copy()
    q[:,:,:2] += offsets[None,:,None]*normal[:,None,:]/pitch[:2]
    signal = np.zeros(len(pos),bool)
    valid = np.ones(len(pos),bool)
    for dz in (-2.,-1.,0.,1.,2.):
        pts = q+[0,0,dz/pitch[2]]
        sample = map_coordinates(volume,pts.reshape(-1,3)[:,::-1].T,order=1,mode='constant',cval=np.nan).reshape(q.shape[:2])
        core = sample[:,3:8].max(1)
        side = np.maximum(np.median(sample[:,:3],axis=1),np.median(sample[:,8:],axis=1))
        valid &= np.isfinite(sample).all(axis=1)
        signal |= core-side>=np.maximum(2.,.20*side)
    return np.where(valid,signal.astype(float),np.nan)


def inspect_residual(table,allowed,surface,seed,native):
    """Measure all surviving sources; only weakly attributed additions can authorize an action."""
    root,kids = tree_index(table)
    order = [root]
    parent = np.full(len(table),-1)
    for u in order:
        order.extend(kids[u])
        parent[kids[u]] = u
    ids = table[:,0].astype(int)
    xyz = table[:,2:5]
    child = np.array(order[1:],int)
    audit = dict(cuts=[],removed_ids=[],removed_um=0.,residual_groups=[],native_blocks=[])
    if not len(child):
        return table,audit
    pitch = surface.pitch
    p = parent[child]
    delta = (xyz[child]-xyz[p])*pitch
    length = np.linalg.norm(delta,axis=1)
    n = np.maximum(1,np.ceil(length/.8).astype(int))
    idx = np.repeat(np.arange(len(child)),n)
    starts = np.cumsum(n)-n
    along = (np.arange(len(idx))-starts[idx]+.5)/n[idx]
    mid = xyz[p[idx]]+along[:,None]*(xyz[child[idx]]-xyz[p[idx]])
    local = LocalSheet(surface)
    faces = local.depths(mid[:,:2])
    near = np.any(abs(mid[:,2,None]-faces)*pitch[2]<=BAND_UM,axis=1)
    lateral = np.linalg.norm(delta[:,:2],axis=1)
    parallel = np.logical_and.reduceat(near,starts)&(length>1e-6)
    at_surface = np.zeros(len(table),bool)
    at_surface[child] = parallel
    aligned = at_surface & np.isin(ids,list(allowed))
    aligned[child] &= np.logical_and.reduceat(np.linalg.norm((mid-seed)*pitch,axis=1)>=MIN_SEED_DISTANCE_UM,starts)
    arc = np.zeros(len(table))
    arc[child] = lateral
    measures = np.zeros(len(table))
    measures[child] = length
    strong = np.zeros(len(mid),float)
    test = aligned[child[idx]]
    if np.any(test):
        strong[test] = surface.ridge(mid[test],delta[idx[test]])
    optical = np.zeros(len(table))
    optical[child] = np.add.reduceat(strong,starts)/n
    all_inside = aligned.copy()
    far = arc.copy()
    for u in reversed(order):
        if kids[u]:
            all_inside[u] = all_inside[u] and all(all_inside[v] for v in kids[u])
            far[u] += max(far[v] for v in kids[u])

    proposals = []
    sample_needed = np.zeros(len(table),bool)
    for u in child[aligned[child]]:
        window = []
        weights = []
        v = u
        span = 0.
        while aligned[v] and span < SHORT_GAP_UM:
            window.append(v)
            step = min(arc[v],SHORT_GAP_UM-span)
            span += step
            weights.append(step)
            if len(kids[parent[v]])!=1:
                break
            v = parent[v]
        if span < SHORT_GAP_UM-1e-8 or sum(weights)<.91*sum(w*measures[i]/max(arc[i],1e-8) if arc[i]>0 else measures[i] for w,i in zip(weights,window)):
            continue
        first = window[-1]
        if not all_inside[first] or far[first]<MIN_RUN_UM:
            continue
        score = float(np.average(optical[window],weights=weights))
        if score<=MAX_GAP_SUPPORT:
            proposals.append((first,u,window,weights,score))
            sample_needed[window] = True

    native_test = sample_needed[child[idx]]
    native_scores = np.full(len(mid),np.nan)
    if native is not None and native_test.any():
        native_scores[native_test] = native.support(mid[native_test],delta[idx[native_test]])
        audit['native_blocks'] = native.checked
    native_edge = np.full(len(table),np.nan)
    native_edge[child] = np.add.reduceat(native_scores,starts)/n
    accepted = {}
    reviews = {}
    for first,end,window,weights,coarse in proposals:
        high = np.average(native_edge[window],weights=weights)
        if not np.isfinite(high):
            reviews[first] = 'native_image_unverified'
        elif high>MAX_GAP_SUPPORT:
            reviews[first] = 'native_ridge_visible'
        elif first not in accepted:
            accepted[first] = dict(gap_first_child=int(ids[first]),gap_last_child=int(ids[end]),gap_on_arm_um=sum(weights),
                                   crop_ridge_fraction=coarse,native_ridge_fraction=float(high),
                                   gap_xyz=[xyz[parent[first]].tolist(),xyz[end].tolist()])
    removed = np.zeros(len(table),bool)
    for u in order[1:]:
        if removed[parent[u]]:
            removed[u] = True
        elif u in accepted:
            group = [u]
            for v in group:
                group.extend(kids[v])
            audit['cuts'].append(dict(parent=int(ids[parent[u]]),child=int(ids[u]),nodes=len(group),
                                      length_um=float(measures[group].sum()),rule='native_confirmed_attachment',
                                      z_range=[float(xyz[group,2].min()),float(xyz[group,2].max())],**accepted[u]))
            removed[u] = True

    # Inventory of maximal connected, parallel sets with original node IDs and review reasons.
    for u in order[1:]:
        if removed[u] or not at_surface[u] or at_surface[parent[u]]:
            continue
        group = [u]
        for v in group:
            group.extend(c for c in kids[v] if at_surface[c] and not removed[c])
        reasons = []
        if any(ids[v] not in allowed for v in group):
            reasons.append('protected_source_or_ownership')
        if any(not aligned[v] and ids[v] in allowed for v in group):
            reasons.append('near_soma')
        if any(not removed[c] and not at_surface[c] for v in group for c in kids[v]):
            reasons.append('continues_outside_observed_sheet')
        reasons.extend(sorted({reviews[v] for v in group if v in reviews}))
        if not reasons:
            reasons.append('no_qualifying_gap_or_short_terminal')
        audit['residual_groups'].append(dict(first_child=int(ids[u]),node_ids=ids[group].tolist(),
                                              length_um=float(measures[group].sum()),reasons=reasons,
                                              z_range=[float(xyz[group,2].min()),float(xyz[group,2].max())]))
    audit['removed_ids'] = ids[removed].tolist()
    audit['removed_um'] = float(measures[removed].sum())
    return table[~removed],audit
