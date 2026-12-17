"""Stop rooted trajectories entering a separate compact, bright three-dimensional body."""
import numpy as np
from scipy import ndimage as nd
import tifffile

from algorithms.tracing.soma_root_topology import tree_index

VERSION = "compact-body-entry-v1"


def candidates(row):
    # Use physical sampling so a bright XY sheet cannot masquerade as a solid body.
    pitch = np.multiply(row["scale"], row["spacing_xyz"])
    stride = np.maximum(1, np.rint(2 / pitch).astype(int))
    image = tifffile.imread(row["image"], maxworkers=1)
    if list(image.shape) != row["shape_zyx"]:
        raise ValueError(f"Image frame mismatch for {row['id']}")
    raw = image[::stride[2], ::stride[1], ::stride[0]].astype("f4")
    del image
    spacing = (pitch * stride)[::-1]
    smooth = nd.gaussian_filter(raw, 4 / spacing)
    peak = nd.maximum_filter(smooth, size=2*np.ceil(9 / spacing).astype(int)+1)
    labels, n = nd.label((smooth == peak) & (smooth > np.percentile(smooth, 99.8)))
    if not n:
        return []
    centers = nd.maximum_position(smooth, labels, np.arange(1, n+1))
    # Uniform angular samples of the radial intensity profile.
    k = np.arange(96) + .5
    z = 1 - 2*k/len(k)
    phi = k*np.pi*(3-np.sqrt(5))
    directions = np.c_[z, np.sqrt(1-z*z)*np.sin(phi), np.sqrt(1-z*z)*np.cos(phi)]
    radii = np.arange(2., 31., 2.)
    rays = directions[:, None, :] * radii[None, :, None] / spacing
    target = np.asarray(row["seed_local_xyz"])
    bodies = []
    for center in centers:
        coords = np.asarray(center) + rays
        profile = nd.map_coordinates(raw, coords.reshape(-1, 3).T, order=1,
                                     mode="constant", cval=np.nan).reshape(len(k), -1)
        valid = np.isfinite(profile[:, -1])
        if valid.mean() < .65:
            continue
        profile = profile[valid]
        core = np.median(profile[:, :2])
        shell = np.median(profile[:, -3:], axis=1)
        bg = np.median(shell)
        if core <= bg + 4*max(1e-5, np.median(abs(shell-bg))):
            continue
        bright = profile > bg + .5*(core-bg)
        widths = 2*np.cumprod(bright, axis=1).sum(axis=1)
        narrow, radius, wide = np.percentile(widths, [20, 50, 80])
        if narrow < 6 or not 8 <= radius <= 20 or wide > 2.5*narrow:
            continue
        xyz = np.asarray(center)[::-1]*stride
        if np.linalg.norm((xyz-target)*pitch) < radius + 20:
            continue
        bodies.append(dict(xyz=xyz.tolist(), radius_um=float(radius),
                           core=float(core), shell=float(bg), narrow_um=float(narrow), wide_um=float(wide)))
    return bodies


def guard(swc, row, bodies):
    """Clip an entering arm; a grazing pass outside the inner core cannot initiate a cut."""
    root, children = tree_index(swc)
    keep = np.ones(len(swc), bool)
    ids = {int(n): i for i, n in enumerate(swc[:, 0])}
    child = np.flatnonzero(swc[:, 6] >= 0)
    parent = np.array([ids[int(n)] for n in swc[child, 6]], dtype=int)
    pitch = np.multiply(row["spacing_xyz"], row["scale"])
    xyz = swc[:, 2:5]*pitch
    vec = xyz[child]-xyz[parent]
    sq = np.maximum(np.einsum("ij,ij->i", vec, vec), 1e-12)
    upstream = np.full(len(swc), -1, int)
    upstream[child] = parent
    cuts = {}
    for body in bodies:
        center = np.asarray(body["xyz"])*pitch
        if np.linalg.norm(center-xyz[root]) <= body["radius_um"] + 20:
            continue
        t = np.clip(np.einsum("ij,ij->i", center-xyz[parent],vec)/sq, 0, 1)
        near = np.linalg.norm(xyz[parent]+t[:, None]*vec-center, axis=1)
        radius = body["radius_um"]
        dist = np.linalg.norm(xyz-center, axis=1)
        for node in child[near <= .90*radius]:
            # Retreat to this body's boundary along an unbranched approach only.
            u = int(node)
            while (upstream[u] != root and len(children[upstream[u]]) == 1
                   and dist[upstream[u]] < 1.35*radius):
                u = int(upstream[u])
            cuts.setdefault(u, body)
    audit = []
    stack = [root]
    while stack:
        u = stack.pop()
        if u in cuts:
            subtree = [u]
            for j in subtree:
                subtree.extend(children[j])
            keep[subtree] = False
            audit.append(dict(parent=int(swc[u, 6]), child=int(swc[u, 0]),
                              center_xyz=cuts[u]["xyz"], removed_nodes=len(subtree)))
        else:
            stack.extend(children[u])
    return keep, audit


REENTRY_VERSION = "cut-edge-reentry-v1"


def guard_reentry(swc, source, base, row, record):
    """Reject a newly attached arm that reproduces a previously blocked approach."""
    root, children = tree_index(swc)
    keep = np.ones(len(swc), bool)
    by_id = {int(n): i for i, n in enumerate(swc[:, 0])}
    original = {int(r[0]): r for r in source}
    retained = {int(r[0]): r for r in base}
    radii = {tuple(b["xyz"]): b["radius_um"] for b in record["foreign_bodies"]}
    pitch = np.multiply(row["scale"], row["spacing_xyz"])
    xyz = swc[:, 2:5] * pitch
    hits = {}
    for cut in record["source_cuts"]:
        parent, child = cut["parent"], cut["child"]
        start = by_id.get(parent)
        if start is None or parent not in retained:
            continue
        if not np.allclose(swc[start, 2:5], original[parent][2:5], rtol=0, atol=1e-5):
            continue
        center = np.asarray(cut["center_xyz"]) * pitch
        radius = radii[tuple(cut["center_xyz"])]
        end = original[child][2:5] * pitch
        axis = end - xyz[start]
        length = np.linalg.norm(axis)
        # Donor matching already uses a 2.75 µm registration tolerance. Short
        # edges alone cannot distinguish a returning arm from a true sister.
        tolerance = 2.75
        if length < 2 * tolerance:
            continue
        axis = axis / length
        for first in children[start]:
            j = first
            walked = 0.
            previous = xyz[start]
            while int(swc[j, 0]) not in retained:
                delta = xyz[j] - xyz[start]
                progress = float(delta @ axis)
                walked += np.linalg.norm(xyz[j] - previous)
                if (progress < -tolerance or walked > length + 2*tolerance
                        or np.linalg.norm(delta-progress*axis) > tolerance):
                    break
                if (progress >= length*.5 and np.linalg.norm(xyz[j]-end) <= tolerance
                        and np.linalg.norm(xyz[j]-center) <= 1.35*radius):
                    hits[first] = dict(source_parent=parent, source_child=child,
                                       center_xyz=cut["center_xyz"], matched_node=int(swc[j, 0]))
                    break
                if len(children[j]) != 1:
                    break
                previous, j = xyz[j], children[j][0]
    audit = []
    active = [root]
    while active:
        j = active.pop()
        if j in hits:
            subtree = [j]
            for k in subtree:
                subtree.extend(children[k])
            if any(int(swc[k, 0]) in retained for k in subtree):
                active.extend(children[j])
                continue
            keep[subtree] = False
            audit.append(dict(**hits[j], parent=int(swc[j, 6]), child=int(swc[j, 0]),
                              removed_nodes=len(subtree)))
        else:
            active.extend(children[j])
    return keep, audit
