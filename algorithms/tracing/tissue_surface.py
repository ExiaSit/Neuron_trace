"""Check neighbor-derived terminal additions against the local tissue surface in the raw stack."""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d, map_coordinates
from scipy.signal import find_peaks

from .soma_root_topology import tree_index

VERSION = "p115-tissue-surface-v1"
BAND_UM = 3.5
MIN_RUN_UM = 18.
MAX_GAP_SUPPORT = .25
MIN_SEED_DISTANCE_UM = 12.


class BrightSurface:
    """Estimate each face independently from neighboring XY patches with dark exterior."""
    def __init__(self, volume, pitch):
        self.vol = volume
        self.pitch = np.asarray(pitch, float)
        self.step = np.maximum(1, np.rint(12 / self.pitch[:2]).astype(int))
        self.tile = lru_cache(maxsize=None)(self._tile)

    def _tile(self, ix, iy):
        x, y = np.array([ix, iy]) * self.step
        dx, dy = self.step
        empty = np.array([np.nan, np.nan])
        if x-dx < 0 or y-dy < 0 or x+dx >= self.vol.shape[2] or y+dy >= self.vol.shape[1]:
            return empty
        a = self.vol[:, y-dy:y+dy+1:max(1,dy//4), x-dx:x+dx+1:max(1,dx//4)]
        profile = np.median(a, axis=(1, 2))
        profile = gaussian_filter1d(profile.astype(float), max(.5, .8/self.pitch[2]))
        return np.array([self._face(profile), len(profile)-1-self._face(profile[::-1])])

    def _face(self, profile):
        dz = self.pitch[2]
        span = max(3, int(round(12/dz)))
        if len(profile) <= 3*span:
            return np.nan
        exterior = np.median(profile[:max(2,span//2)])
        # Relative to each stack's own intensity scale. Reject profiles with no
        # air-to-tissue transition or with a bright bulk and no distinct surface peak.
        dynamic = np.percentile(profile, 98)-exterior
        if dynamic <= max(2., .5*exterior):
            return np.nan
        starts = np.flatnonzero(profile > exterior+.35*dynamic)
        if not len(starts):
            return np.nan
        entry = starts[0]
        peaks, _ = find_peaks(profile)
        for z in peaks[(peaks >= entry) & ((peaks-entry)*dz <= 9)]:
            if z < span or z+span >= len(profile):
                continue
            peak = profile[z]-exterior
            outside = np.median(profile[z-span:z-span//2])-exterior
            inside = np.median(profile[z+span//2:z+span+1])-exterior
            if peak >= .55*dynamic and outside < .22*peak and .035*peak < inside < .80*peak:
                return float(z)
        return np.nan

    def depths(self, xy):
        grid = xy/self.step
        ij = np.floor(grid).astype(int)
        frac = grid-ij
        corners = []
        for ox, oy in ((0,0),(1,0),(0,1),(1,1)):
            keys, inverse = np.unique(ij+[ox,oy], axis=0, return_inverse=True)
            corners.append(np.array([self.tile(*k) for k in keys])[inverse])
        # Require four nearby independent depth profiles with a coherent peak.
        patches = np.stack(corners)
        agree = np.ptp(patches,axis=0)*self.pitch[2] <= 4
        u,v = frac.T
        weights = np.array([(1-u)*(1-v),u*(1-v),(1-u)*v,u*v])
        return np.where(agree,(patches*weights[:,:,None]).sum(0),np.nan)

    def ridge(self, xyz, tangent):
        """Compare the core against BOTH lateral flanks at matching Z in a three-slice slab."""
        normal = np.column_stack((-tangent[:,1],tangent[:,0]))
        normal /= np.maximum(np.linalg.norm(normal,axis=1,keepdims=True),1e-8)
        offsets = np.array([-6,-4,-3,-1,0,1,3,4,6])
        q = np.broadcast_to(xyz[:,None,:],(len(xyz),len(offsets),3)).copy()
        q[:,:,:2] += offsets[None,:,None]*normal[:,None,:]/self.pitch[:2]
        values = []
        for dz in (-1.,0.,1.):
            coords = (q+[0,0,dz/self.pitch[2]]).reshape(-1,3)
            values.append(map_coordinates(self.vol,coords[:,::-1].T,order=1,
                                          output=np.float32,mode='constant',cval=np.nan).reshape(q.shape[:2]))
        profiles = np.max(values,axis=0)
        core = profiles[:,3:6].max(1)
        flank = np.maximum(np.median(profiles[:,:3],axis=1),np.median(profiles[:,6:],axis=1))
        # Empirical contrast test; consistent bilateral contrast protects a fiber even on the sheet.
        return ~np.isfinite(flank) | (core-flank >= np.maximum(2., .25*flank))


def filter_additions(table, neighbor_ids, surface, seed_xyz):
    """Remove only entirely eligible terminal subtrees; retain ancestors of any protected edge."""
    root,kids = tree_index(table)
    ids = table[:,0].astype(int)
    xyz = table[:,2:5]
    pitch = surface.pitch
    order = [root]
    parent = np.full(len(table),-1)
    for u in order:
        order.extend(kids[u])
        parent[kids[u]] = u
    child = np.flatnonzero(np.isin(ids,list(neighbor_ids)) & (parent>=0))
    empty = dict(cuts=[], removed_ids=[], removed_um=0., near_surface_um=0., retained_near_surface_um=0.)
    if not len(child):
        return table, empty
    p = parent[child]
    delta = (xyz[child]-xyz[p])*pitch
    length = np.linalg.norm(delta,axis=1)
    n = np.maximum(1,np.ceil(length/1.).astype(int))
    idx = np.repeat(np.arange(len(child)),n)
    start = np.cumsum(n)-n
    t = (np.arange(len(idx))-start[idx]+.5)/n[idx]
    mid = xyz[p[idx]]+t[:,None]*(xyz[child[idx]]-xyz[p[idx]])
    faces = surface.depths(mid[:,:2])
    residual = np.abs(mid[:,2,None]-faces)*pitch[2]
    near = np.any(residual<=BAND_UM,axis=1)
    safe = near & (np.linalg.norm((mid-seed_xyz)*pitch,axis=1) >= MIN_SEED_DISTANCE_UM)
    # Tangency and the full parent edge matter, including the donor's attachment edge.
    lateral = np.linalg.norm(delta[:,:2],axis=1)
    candidate = np.logical_and.reduceat(safe,start) & (lateral >= .91*length) & (length>1e-6)
    measures = np.zeros(len(table))
    measures[child] = length
    lateral_um = np.zeros(len(table))
    lateral_um[child] = lateral
    aligned = np.zeros(len(table),bool)
    aligned[child] = candidate
    strong = np.zeros(len(mid),bool)
    use = candidate[idx]
    if np.any(use):
        strong[use] = surface.ridge(mid[use],delta[idx[use]])
    support = np.zeros(len(table))
    support[child] = np.add.reduceat(strong.astype(float),start)/n
    # Find a sustained unsupported connection before allowing distal surface
    # texture to contribute a new branch. A bright distal segment alone does
    # not establish its connection to the target. Evaluate each path separately.
    gap_start = np.full(len(table),-1)
    gap_fraction = np.ones(len(table))
    for u in child[candidate]:
        span = signal = 0.
        v = u
        while v != root and aligned[v] and span < MIN_RUN_UM:
            step = min(lateral_um[v],MIN_RUN_UM-span)
            span += step
            signal += step*support[v]
            first = v
            v = parent[v]
        if span >= MIN_RUN_UM-1e-8 and signal/span <= MAX_GAP_SUPPORT:
            gap_start[u] = first
            gap_fraction[u] = signal/span

    # A weak interval on a shared ancestor cannot authorize cutting a daughter
    # that has its own strong attachment. Require the interval to end inside
    # the removed subtree, with at least half its length beyond the last fork.
    terminal = aligned.copy()
    for u in reversed(order):
        if kids[u]:
            terminal[u] = terminal[u] and all(terminal[v] for v in kids[u])
    witness = {}
    for end in np.flatnonzero((gap_start>=0) & terminal):
        u = end
        overlap = lateral_um[u]
        while u != gap_start[end] and len(kids[parent[u]]) == 1 and terminal[parent[u]]:
            u = parent[u]
            overlap += lateral_um[u]
        if overlap >= MIN_RUN_UM/2:
            # Prefer a window entirely on this arm; then the lower contrast.
            rank = (min(overlap,MIN_RUN_UM),-gap_fraction[end])
            if u not in witness or rank>witness[u][0]:
                witness[u] = (rank,end)
    removed = np.zeros(len(table),bool)
    cuts = []
    for u in order[1:]:
        if removed[parent[u]]:
            removed[u] = True
        elif u in witness:
            group = [u]
            for v in group:
                group.extend(kids[v])
            (_,end) = witness[u]
            cuts.append(dict(parent=int(ids[parent[u]]),child=int(ids[u]),nodes=len(group),
                             length_um=float(measures[group].sum()),gap_first_child=int(ids[gap_start[end]]),
                             gap_last_child=int(ids[end]),gap_on_arm_um=float(witness[u][0][0]),
                             gap_ridge_fraction=float(gap_fraction[end]),
                             bilateral_ridge_fraction=float(np.average(support[group],weights=measures[group])),
                             z_range=[float(xyz[group,2].min()),float(xyz[group,2].max())]))
            removed[u] = True
    amount = float(measures[removed].sum())
    total = float(measures[aligned].sum())
    return table[~removed], dict(cuts=cuts,removed_ids=ids[removed].tolist(),removed_um=amount,
                                 near_surface_um=total,retained_near_surface_um=total-amount)
