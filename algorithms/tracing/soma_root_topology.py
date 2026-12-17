"""Represent branches leaving the segmented soma without counting internal APP2 forks."""
import json
from pathlib import Path

import numpy as np
from scipy import ndimage
import tifffile

VERSION = 'p115-measured-soma-v3'


def tree_index(swc):
    ids = swc[:, 0].astype(np.int64)
    parents = swc[:, 6].astype(np.int64)
    if (not np.isfinite(swc).all() or not np.array_equal(swc[:, 0], ids)
            or not np.array_equal(swc[:, 6], parents) or len(set(ids)) != len(ids)
            or (ids < 1).any() or np.sum(parents == -1) != 1):
        raise ValueError("Invalid SWC identities or root")
    root = int(np.flatnonzero(parents == -1)[0])
    rows = {node: i for i, node in enumerate(ids)}
    children = [[] for _ in ids]
    for i, parent in enumerate(parents):
        if parent != -1:
            children[rows[parent]].append(i)
    stack = [root]
    count = 0
    while stack:
        node = stack.pop()
        count += 1
        stack.extend(children[node])
    if count != len(ids):
        raise ValueError("Disconnected SWC")
    return root, children


class SomaComponent:
    def __init__(self, mask, origin_xyz):
        self.mask = mask
        self.origin = np.asarray(origin_xyz, dtype=int)

    def contains(self, xyz):
        idx = np.floor(np.asarray(xyz) + .5).astype(int) - self.origin
        valid = ((idx >= 0) & (idx < self.mask.shape[::-1])).all(axis=1)
        inside = np.zeros(len(idx), dtype=bool)
        inside[valid] = self.mask[tuple(idx[valid, ::-1].T)]
        return inside

    def contains_edge(self, a, b):
        """Check endpoints and every voxel traversed between half-integer voxel faces."""
        if not self.contains(np.array([a, b])).all():
            return False
        delta = b - a
        cuts = [0., 1.]
        for axis in range(3):
            if delta[axis] == 0:
                continue
            lo, hi = sorted((a[axis], b[axis]))
            faces = np.arange(np.floor(lo + .5) + .5, hi, 1.)
            cuts.extend((faces - a[axis]) / delta[axis])
        times = np.unique(cuts)
        mid = (times[:-1] + times[1:]) / 2
        return bool(self.contains(a + mid[:, None]*delta).all())


def registered_origin(spec, metadata, bounds, mask_shape):
    """Resolve old, inconsistently named crop bounds against the saved raw crop."""
    zy = bounds[[4, 2, 0]]
    zx = bounds[[2, 4, 0]]
    if np.array_equal(zy, zx):
        return zy, {'origin_check': 'axis_orders_coincide'}
    order = metadata.get('bounds_order')
    if order in ('ZYX', 'ZXY'):
        return (zy if order == 'ZYX' else zx), {'origin_check': 'declared', 'bounds_order': order}
    meta_path = Path(spec['soma_json'])
    crop_path = Path(spec.get('crop') or meta_path.with_name(meta_path.stem + '_0000.tif'))
    evidence = {'intensity_crop': str(crop_path)}
    if not crop_path.is_file():
        return None, {**evidence, 'status': 'unverified_soma_crop_axes'}
    saved = tifffile.imread(crop_path)
    if saved.shape != mask_shape or saved.ndim != 3:
        return None, {**evidence, 'status': 'soma_crop_shape_mismatch'}
    try:
        raw = tifffile.memmap(spec['raw'], mode='r')
    except ValueError:
        raw = tifffile.imread(spec['raw'], maxworkers=1)
    matches = []
    for order, perm in [('ZYX', [0,1,2]), ('ZXY', [0,2,1])]:
        start, end = bounds[::2][perm], bounds[1::2][perm]
        lo, hi = np.maximum(0, start), np.minimum(raw.shape, end)
        if np.any(hi <= lo) or np.any(hi - start > saved.shape):
            continue
        block = np.zeros(saved.shape, dtype=raw.dtype)
        block[tuple(slice(i,j) for i,j in zip(lo-start,hi-start))] = raw[
            tuple(slice(i,j) for i,j in zip(lo,hi))]
        match = np.array_equal(block, saved)
        low, high = block.min(), block.max()
        if not match and saved.dtype == np.uint8 and high > low:
            match = np.array_equal(((block-low)/(high-low)*255).astype(np.uint8), saved)
        if match:
            matches.append(order)
    if len(matches) != 1:
        return None, {**evidence, 'status': 'unverified_soma_crop_axes', 'matching_orders': matches}
    order = matches[0]
    return (zy if order == 'ZYX' else zx), {**evidence, 'origin_check': 'exact_intensity_crop', 'bounds_order': order}


def measured_component(row):
    """Select the registered seed component in the measured ZYX segmentation crop."""
    manifest = row.get('pipeline_input_manifest')
    if not manifest or not Path(manifest).is_file():
        return None, {'status': 'no_soma_manifest'}
    spec = json.loads(Path(manifest).read_text())
    if str(spec['id']) != row['id'] or Path(spec['raw']).resolve() != Path(row['image']).resolve():
        return None, {'status': 'unregistered_soma_mask'}
    if not all(spec.get(k) and Path(spec[k]).is_file() for k in ('soma_json', 'soma_mask')):
        return None, {'status': 'missing_soma_mask'}
    metadata = json.loads(Path(spec['soma_json']).read_text())
    bounds = np.asarray(metadata['bounds_1um_zxy'])
    if bounds.shape != (6,) or not np.array_equal(bounds, bounds.astype(int)):
        raise ValueError('Invalid soma crop origin')
    mask = tifffile.imread(spec['soma_mask']) > 0
    if mask.ndim != 3:
        raise ValueError('Expected 3D soma segmentation')
    origin, registration = registered_origin(spec, metadata, bounds.astype(int), mask.shape)
    if origin is None:
        return None, registration
    image_shape = np.asarray(row['shape_zyx'])[::-1]
    # Clip historical padded crops to the image before component labelling.
    lo = np.maximum(0, -origin)
    hi = np.minimum(mask.shape[::-1], image_shape-origin)
    if np.any(hi <= lo):
        return None, {'status': 'soma_crop_outside_image'}
    mask = mask[tuple(slice(a,b) for a,b in zip(lo[::-1],hi[::-1]))]
    origin = origin + lo
    seed = np.floor(np.asarray(row['seed_local_xyz']) + .5).astype(int) - origin
    meta = dict(mask=spec['soma_mask'], crop=spec['soma_json'], origin_xyz=origin.tolist(), **registration)
    if np.any(seed < 0) or np.any(seed >= mask.shape[::-1]) or not mask[tuple(seed[::-1])]:
        return None, {**meta, 'status': 'registered_seed_outside_mask'}
    labels, _ = ndimage.label(mask, np.ones((3, 3, 3), bool))
    return SomaComponent(labels == labels[tuple(seed[::-1])], origin), meta


def normalize(swc, soma):
    """Contract forked, root-connected paths only inside the measured target soma.

    Retain the last internal node and the original outward edge at each exit.
    Never follow a fiber back into the mask after its first exit.
    """
    root, children = tree_index(swc)
    xyz = swc[:, 2:5]
    inside = soma.contains(xyz)
    record = dict(removed_ids=[], reparented=[], internal_fork_ids=[], deferred_arms=[],
                  bent_exit_paths=[])
    if not inside[root]:
        return swc, {**record, 'status': 'swc_root_outside_mask'}
    keep = np.ones(len(swc), dtype=bool)
    result = swc.copy()
    ids = swc[:, 0].astype(int)
    for arm in children[root]:
        if not inside[arm] or not soma.contains_edge(xyz[root], xyz[arm]):
            continue
        stem, exits = [], set()
        parent = {arm: root}
        stack = [arm]
        while stack:
            node = stack.pop()
            stem.append(node)
            for ch in children[node]:
                if inside[ch] and soma.contains_edge(xyz[node], xyz[ch]):
                    parent[ch] = node
                    stack.append(ch)
                else:
                    exits.add(node)
        forks = [i for i in stem if len(children[i]) > 1]
        if not forks or not exits:
            continue
        # An exit in a concavity may need an original bend. Walk its measured
        # interior path back to the first ancestor visible from the root.
        # The arm itself is always reachable by its already verified edge.
        visible = {arm: True}
        retained, anchors = set(), set()
        for outlet in sorted(exits):
            node = outlet
            path = [node]
            while True:
                if node not in visible:
                    visible[node] = soma.contains_edge(xyz[root], xyz[node])
                if visible[node]:
                    break
                node = parent[node]
                path.append(node)
            retained.update(path)
            anchors.add(node)
            if len(path) > 1:
                record['bent_exit_paths'].append(ids[[root, *reversed(path)]].tolist())
        record['internal_fork_ids'].extend(int(ids[i]) for i in forks)
        for i in stem:
            if i not in retained:
                keep[i] = False
            elif i in anchors and swc[i, 6] != ids[root]:
                record['reparented'].append([int(ids[i]), int(swc[i, 6]), int(ids[root])])
                result[i, 6] = ids[root]
    record['removed_ids'] = ids[~keep].tolist()
    changed = bool(record['removed_ids'] or record['reparented'])
    if changed:
        result = result[keep]
        tree_index(result)
    return (result if changed else swc), {**record, 'status': 'corrected' if changed else 'unchanged'}
