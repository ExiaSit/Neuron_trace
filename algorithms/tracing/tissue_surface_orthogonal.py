"""Compare a candidate's XZ and YZ axial profiles with the measured surface on either side."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import map_coordinates, distance_transform_edt

from .soma_root_topology import tree_index
from .tissue_surface import BAND_UM
from .tissue_surface_residual import LocalSheet

VERSION = 'p115-tissue-surface-v3'


def side_profiles(volume, xyz, pitch, tangent):
    """Per station, measure sheet agreement and excess fiber contrast in each orthogonal reslice.

    A third cross-section normal to the horizontal tangent protects oblique fibers.
    Pointwise outcomes are kept separately for interpretation in the review.
    """
    n = len(xyz)
    normal = np.column_stack((-tangent[:,1],tangent[:,0]))
    normal /= np.maximum(1e-8,np.linalg.norm(normal,axis=1,keepdims=True))
    axes = [np.broadcast_to([1.,0.],(n,2)),np.broadcast_to([0.,1.],(n,2)),normal]
    lateral = np.array([-5.,-3.5,-1.,0.,1.,3.5,5.])
    heights = np.arange(-5.,6.)
    outcome = np.full((n,3,3),np.nan)
    for i,axis in enumerate(axes):
        coords = np.broadcast_to(xyz[:,None,None,:],(n,len(lateral),len(heights),3)).copy()
        coords[:,:,:,:2] += (axis[:,None,None,:]*lateral[None,:,None,None])/pitch[:2]
        coords[:,:,:,2] += heights/pitch[2]
        v = map_coordinates(volume,coords.reshape(-1,3)[:,::-1].T,output=np.float32,order=1,
                            mode='constant',cval=np.nan).reshape(n,len(lateral),len(heights))
        left,right = v[:,:2].mean(1),v[:,5:].mean(1)
        center = v[:,3,:]
        flank = (left+right)/2
        # On the section surface, both sides rise and fall at the same depth as the center.
        # The correlation is scale-free; amplitude contrast is tested separately below.
        centered = center-center.mean(1,keepdims=True)
        bg = flank-flank.mean(1,keepdims=True)
        corr = (centered*bg).sum(1)/np.maximum(np.linalg.norm(centered,axis=1)*np.linalg.norm(bg,axis=1),1e-6)
        peak = np.argmax(center,axis=1)
        same_z = ((abs(peak-np.argmax(left,axis=1))<=2)&(abs(peak-np.argmax(right,axis=1))<=2)
                  &(abs(heights[peak])<=2))
        amplitude = center.max(1)-np.minimum(center[:,0],center[:,-1])
        observed = amplitude>np.maximum(1.,.18*center.max(1))
        sheet = same_z & observed & (corr>=.80)
        # Accept a narrow localized signal anywhere within ±2 µm of the traced depth.
        core = v[:,2:5,3:8].max(1)
        stronger_flank = np.maximum(left[:,3:8],right[:,3:8])
        ridge = np.any(core-stronger_flank>np.maximum(1.,.25*stronger_flank),axis=1)
        # Fit the common axial waveform outside the putative fiber (|dz| >= 3).
        # Limit its gain so a genuinely brighter fiber cannot be fitted away.
        wings = abs(heights)>=3
        bc = flank[:,wings].mean(1)
        cc = center[:,wings].mean(1)
        wx = flank[:,wings]-bc[:,None]
        wy = center[:,wings]-cc[:,None]
        gain = np.clip((wx*wy).sum(1)/np.maximum((wx*wx).sum(1),1e-6),.75,1.35)
        expected = cc[:,None]+gain[:,None]*(flank-bc[:,None])
        error = np.max(abs(center-expected),axis=1)
        explained = error <= .22*np.maximum(amplitude,1.)
        # Independently protect a strong spatial ridge even if its depth profile
        # happens to be similar to that of the surrounding sheet.
        strong_ridge = np.any(core-stronger_flank>np.maximum(2.,.50*stronger_flank),axis=1)
        distinctive = strong_ridge | (ridge & ~explained)
        good = np.isfinite(v).all(axis=(1,2))
        outcome[good,i,0] = sheet[good]
        outcome[good,i,1] = ridge[good]
        outcome[good,i,2] = distinctive[good]
    return outcome


@dataclass
class Measurements:
    rows: np.ndarray
    lengths: np.ndarray
    xyz: np.ndarray
    near: np.ndarray
    guard: np.ndarray
    coarse: np.ndarray
    native: np.ndarray
    blocks: list


def measure(table,surface,seed,soma,evidence):
    ids = {int(q[0]):k for k,q in enumerate(table)}
    child = np.flatnonzero(table[:,6]>=0)
    parents = [ids[int(p)] for p in table[child,6]]
    xyz = table[:,2:5]
    delta = (xyz[child]-xyz[parents])*surface.pitch
    length = np.linalg.norm(delta,axis=1)
    steps = np.maximum(1,np.ceil(length/.8).astype(int))
    local = np.repeat(np.arange(len(child)),steps)
    starts = np.cumsum(steps)-steps
    t = (np.arange(len(local))-starts[local]+.5)/steps[local]
    q = xyz[child[local]]-(1-t[:,None])*delta[local]/surface.pitch
    near = np.zeros(len(q),bool)
    if len(q):
        faces = LocalSheet(surface).depths(q[:,:2])
        near = np.any(abs(faces-q[:,2,None])*surface.pitch[2]<=BAND_UM,axis=1)
    if soma is None:
        guard = np.linalg.norm((q-seed)*surface.pitch,axis=1)<=12
    else:
        # Two microns outside the measured soma are also protected. Pad before computing the EDT.
        pad = np.ceil(3/surface.pitch).astype(int)
        mask = np.pad(soma.mask,[(k,k) for k in pad[::-1]])
        edt = distance_transform_edt(~mask,sampling=surface.pitch[::-1])
        coord = q-soma.origin+pad
        guard = map_coordinates(edt,coord[:,::-1].T,order=1,mode='constant',cval=np.inf)<=2.
    both = near & ~guard
    coarse = np.full((len(q),3,3),np.nan)
    native = np.full_like(coarse,np.nan)
    if both.any():
        coarse[both] = side_profiles(surface.vol,q[both],surface.pitch,delta[local[both]])
        if evidence is not None:
            take = np.flatnonzero(both)
            for ii,vol,pos in evidence.registered_blocks(q[take],[8.,8.,8.]):
                native[take[ii]] = side_profiles(vol,pos,evidence.pitch,delta[local[take[ii]]])
    return Measurements(child[local],length[local]/steps[local],q,near,guard,coarse,native,
                        evidence.checked if evidence is not None else [])


def decide(table, data, allowed, native_ids, measured_soma, pitch, target_distance, request=None):
    ids = table[:,0].astype(int)
    root,kids = tree_index(table)
    order = [root]
    parent = np.full(len(table),-1)
    for u in order:
        order.extend(kids[u])
        parent[kids[u]]=u
    # Preserve every protected deep descendant and every crossing into the soma.
    safe = np.ones(len(table),bool)
    sheet = np.ones(len(table),bool)
    np.logical_and.at(safe,data.rows,~data.guard)
    np.logical_and.at(sheet,data.rows,data.near)
    sheet[root] = safe[root] = False
    donor = np.isin(ids,list(allowed))
    base = np.isin(ids,list(native_ids))
    permitted = donor | (base & measured_soma)
    permitted &= safe
    terminal = sheet.copy()
    donor_only = donor.copy()
    editable = permitted.copy()
    for u in reversed(order):
        terminal[u] &= all(terminal[k] for k in kids[u])
        donor_only[u] &= all(donor_only[k] for k in kids[u])
        editable[u] &= all(editable[k] for k in kids[u])
    # The measurement rows are grouped in input order. Never average an entire
    # sparse parent edge when only its proximal portion is in the evidence window.
    counts = np.bincount(data.rows,minlength=len(table))
    starts = np.cumsum(counts)-counts
    removed = np.zeros(len(table),bool)
    actions = []
    for u in order[1:]:
        if removed[parent[u]]:
            removed[u] = True
            continue
        if not editable[u] or not sheet[u]:
            continue
        mixed = not terminal[u]
        if mixed and not donor_only[u]:
            continue
        window = 18. if mixed else (12. if not donor_only[u] else 8.)
        v = u
        length = 0.
        indices = []
        arm = []
        while permitted[v] and sheet[v] and length<window:
            ix = np.arange(starts[v],starts[v]+counts[v])
            indices.extend(ix)
            length += data.lengths[ix].sum()
            arm.append(int(ids[v]))
            if len(kids[v])!=1:
                break
            v = kids[v][0]
        if length+1e-6<window:
            continue
        ix = np.asarray(indices)
        w = data.lengths[ix]
        t = np.cumsum(w)-w
        take = (t<window-1e-9)&(w>0)
        weights = np.minimum(w[ take ],window-t[take])
        ix = ix[take]
        if not len(ix) or not np.isfinite(data.coarse[ix]).all():
            continue
        # Require a surface-parallel attachment and avoid a return into the soma between nodes.
        segment = table[data.rows[ix],2:5]-table[parent[data.rows[ix]],2:5]
        physical = segment*pitch
        xy_arc = np.linalg.norm(physical[:,:2],axis=1)/np.maximum(1e-8,np.linalg.norm(physical,axis=1))
        if np.average(xy_arc,weights=weights)<.91:
            continue
        co = np.average(data.coarse[ix],axis=0,weights=weights)
        if co[:2,0].min()<.65 or co[:,2].max()>.25:
            continue
        if request is not None:
            request[ix] = True
            continue
        if not np.isfinite(data.native[ix]).all():
            continue
        na = np.average(data.native[ix],axis=0,weights=weights)
        if na[:2,0].min()<.65 or na[:,2].max()>.25:
            continue
        if mixed:
            # Discarding a bridge with deeper descendants requires corroboration
            # in each half of the attachment, as well as weak donor ownership downstream.
            halves = np.clip(window/2-t[take],0,weights)
            if any(np.average(data.native[ix],axis=0,weights=part)[:,2].max()>.25
                   for part in (halves,weights-halves)):
                continue
        group = [u]
        for g in group:
            group.extend(kids[g])
        if not donor_only[u] and any(len(kids[g])>1 for g in group):
            continue
        if mixed:
            downstream = np.isin(data.rows,group)
            downstream[ix] = False
            if data.lengths[downstream & (target_distance<=3.)].sum()>=5.:
                continue
        removed[u] = True
        actions.append(dict(parent=int(ids[parent[u]]),child=int(ids[u]),window_um=window,
                            mixed=bool(mixed),has_base=not bool(donor_only[u]),window_child_ids=arm,
                            first_xyz=data.xyz[ix[0]].tolist(),last_xyz=data.xyz[ix[-1]].tolist(),
                            crop_profiles=co.tolist(),native_profiles=na.tolist(),
                            removed_ids=ids[group].tolist()))
    return actions,removed
