"""Physical 1 µm sampling for the final 0.84 section export."""
import hashlib
import io
import math
from pathlib import Path

import numpy as np

from vendor.pylib import swc_handler as pylib

VERSION = 'pylib-physical-step1-v1'
STEP_UM = 1.0
MAX_ARC_LOSS = 0.01


def digest(data):
    return hashlib.sha256(data).hexdigest()


def _measure(tree, pitch):
    # Source IDs can be noncontiguous and parents can follow children.
    index = {int(uid): i for i, uid in enumerate(tree[:, 0])}
    parents = tree[:, 6].astype(int)
    child = np.flatnonzero(parents != -1)
    parent = np.asarray([index[p] for p in parents[child]], dtype=int)
    degree = np.bincount(parent, minlength=len(tree))
    lengths = np.linalg.norm((tree[child, 2:5] - tree[parent, 2:5])*pitch, axis=1)
    return degree, lengths


def process(source, destination, pitch):
    """Validate the exact bytes to be published. Never resample the old final."""
    source, destination = Path(source), Path(destination)
    raw = source.read_bytes()
    text = raw.decode('utf-8-sig')
    rows, comments, audit = pylib.resample_swc_physical_core(
        io.StringIO(text), pitch, STEP_UM, max_arc_loss=MAX_ARC_LOSS)
    data = (''.join(comments) + ''.join(rows)).encode('utf-8')
    original = np.loadtxt(io.StringIO(text), ndmin=2)
    result = np.loadtxt(rows, ndmin=2)
    if (result.shape[1] != 7 or not np.isfinite(result).all() or (result[:, 5] < 0).any()
            or result[0, 6] != -1 or result[0, 1] != 1 or (result[1:, 1] != 3).any()
            or not np.array_equal(result[:, 0], np.arange(1, len(result)+1))
            or not np.array_equal(result[:, 6], result[:, 6].astype(int))
            or (result[1:, 6] < 1).any() or (result[1:, 6] >= result[1:, 0]).any()):
        raise ValueError('Malformed resampled SWC')
    deg0, dist0 = _measure(original, pitch)
    deg, dist = _measure(result, pitch)
    length, before = math.fsum(dist), math.fsum(dist0)
    if ((dist <= 0).any() or (dist > STEP_UM + 1e-8).any()
            or length > before + 1e-7 or length < before*(1-MAX_ARC_LOSS) - 1e-7):
        raise ValueError('Invalid physical length after resampling')
    keys = (deg0 != 1) | (original[:, 6] == -1)
    mapped = np.array([audit['key_ids'][int(k)] for k in original[keys, 0]]) - 1
    if (not np.array_equal(original[keys, 2:5], result[mapped, 2:5])
            or not np.array_equal(original[original[:, 6] == -1, 2:6], result[:1, 2:6])
            or set(mapped) != set(np.flatnonzero(deg != 1)) | {0}
            or len(set(mapped)) + len(audit['merged']) != len(mapped)):
        raise ValueError('Key point changed during resampling')
    if source.read_bytes() != raw:
        raise ValueError('Input changed during physical resampling')
    with destination.open('xb') as f:
        f.write(data)
    return dict(input_sha256=digest(raw), sha256=digest(data), bytes=len(data),
                original_nodes=len(original), nodes=len(result), original_length_um=before,
                length_um=length, selected=length > 20., root_shift_um=0.,
                original_forks=int((deg0 > 1).sum()), forks=int((deg > 1).sum()),
                original_tips=int((deg0 == 0).sum()), tips=int((deg == 0).sum()),
                merged=audit['merged'], split_tail=audit['split_tail'],
                bend_anchors=audit['bend_anchors'])
