"""Rooted native APP2 selection and evidence-supported branch transfers across overlapping crops."""

import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import coo_matrix, load_npz
from scipy.sparse.csgraph import dijkstra
from numba import njit


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def local(x, r, spacing):
    return (x / spacing - r["offset"] + 0.5) / r["scale"] - 0.5


def units(x):
    return x / np.maximum(1e-10, np.linalg.norm(x, axis=1))[:, None]


class Tree:
    def __init__(self, a):
        self.x, self.rad, self.ids, self.parent = a[:, :3], a[:, 3], a[:, 4].astype("i"), a[:, 5].astype("i")
        n = len(a)
        cp = np.flatnonzero(self.parent >= 0)
        self.root = np.flatnonzero(self.parent < 0).item()
        self.id_index = {node: i for i, node in enumerate(self.ids)}
        pa = self.parent[cp]
        diff = self.x[cp] - self.x[pa]
        self.length = np.zeros(n)
        self.length[cp] = np.linalg.norm(diff, axis=1)
        direction = units(diff)
        # A tangent at each node estimates the local axis of the native fiber.
        tensors = (direction[:, :, None] * direction[:, None, :]).reshape(-1, 9)
        tensor = np.zeros((n, 9))
        np.add.at(tensor, cp, tensors)
        np.add.at(tensor, pa, tensors)
        self.tangent = np.linalg.eigh(tensor.reshape(-1, 3, 3))[1][:, :, -1]
        self.cp = cp
        self.pa = pa


@njit(cache=True)
def rooted_subset(order, parents, length, score, threshold, cap):
    n = len(parents)
    payoff = np.zeros(n)
    use = np.zeros(n, np.bool_)
    for j in range(len(order) - 1, -1, -1):
        u = order[j]
        p = parents[u]
        if p < 0:
            use[u] = True
        else:
            v = payoff[u] + length[u] * (score[u] - threshold)
            if v > 0:
                use[u] = True
                payoff[p] += min(cap, v)
    for u in order:
        if parents[u] >= 0:
            use[u] = use[u] and use[parents[u]]
    return use


@njit(cache=True)
def remove_short(keep, order, parent, length, min_length):
    # Recompute degrees after each pass, keeping original coordinates and branchpoints.
    for _ in range(32):
        degree = np.zeros(len(parent), np.int32)
        for u in order:
            if keep[u] and parent[u] >= 0:
                degree[parent[u]] += 1
        removed = False
        for leaf in order:
            if not keep[leaf] or degree[leaf] != 0 or parent[leaf] < 0:
                continue
            u = leaf
            total = 0.0
            while parent[u] >= 0:
                total += length[u]
                u = parent[u]
                if degree[u] != 1 or parent[u] < 0:
                    break
            if total < min_length and not (parent[u] < 0 and degree[u] == 1):
                c = leaf
                while c != u:
                    keep[c] = False
                    c = parent[c]
                removed = True
        if not removed:
            return
    return


@njit(cache=True)
def extend_novel(keep, order, parent, edge_length, distance, run_threshold, separation):
    run = np.zeros(len(keep))
    good = np.zeros(len(keep), np.bool_)
    for u in order:
        p = parent[u]
        if keep[u] and p >= 0 and distance[u] > separation:
            run[u] = (run[p] if distance[p] > separation else 0.0) + edge_length[u]
            good[u] = run[u] >= run_threshold
    for j in range(len(order) - 1, -1, -1):
        u = order[j]
        p = parent[u]
        if good[u] and p >= 0:
            good[p] = True
    return good


class NativeInputs:
    """Load an ordered catalog of original trees and a sparse edge-by-soma score matrix."""

    def __init__(self, cache):
        cache = Path(cache)
        manifest = json.loads((cache / "manifest.json").read_text())
        self.records = records = manifest["cells"]
        self.spacing = spacing = np.asarray(manifest["spacing_um_xyz"], dtype=float)
        if spacing.shape != (3,) or not np.isfinite(spacing).all() or min(spacing) <= 0:
            raise ValueError("Invalid native XYZ spacing")
        cell_ids = [r["id"] for r in records]
        if (
            not records
            or len(set(cell_ids)) != len(records)
            or any(
                not isinstance(cid, str) or not cid or cid in (".", "..") or Path(cid).name != cid
                for cid in cell_ids
            )
        ):
            raise ValueError("Invalid or duplicate cell id")
        if (
            sha(cache / "scores.npz") != manifest["score_sha"]
            or sha(cache / "nodes.npy") != manifest["node_sha"]
        ):
            raise ValueError("Native APP2 scoring cache checksum mismatch")
        self.data = data = np.load(cache / "nodes.npy", mmap_mode="r", allow_pickle=False)
        self.scoremat = scoremat = load_npz(cache / "scores.npz").tocsc()
        self.offsets = offsets = np.r_[0, np.cumsum(manifest["sizes"])]
        if len(offsets) != len(records) + 1 or np.any(np.diff(offsets) < 1) or data.shape != (offsets[-1], 6):
            raise ValueError("Mismatched original tree and node counts")
        if (
            scoremat.shape != (len(data), len(records))
            or not np.isfinite(scoremat.data).all()
            or np.any(scoremat.data < 0)
            or np.any(scoremat.data > 1.002)
        ):
            raise ValueError("Expected finite probabilities aligned to source nodes and soma order")
        self.bounds = []
        self.trees = []
        if len(manifest["shapes"]) != len(records):
            raise ValueError("Missing crop metadata")
        for r, shape, start, end in zip(records, manifest["shapes"], offsets[:-1], offsets[1:]):
            expected_path = (cache / r["input"]).resolve(strict=True)
            if sha(expected_path) != r["sha"]:
                raise ValueError(f"APP2 source checksum mismatch for {r['id']}")
            off = np.asarray(r["offset"], float)
            scale = np.asarray(r["scale"], float)
            shape = np.asarray(shape)
            if (
                any(v.shape != (3,) for v in (off, scale, shape))
                or not np.isfinite(off).all()
                or not np.isfinite(scale).all()
                or min(scale) <= 0
                or min(shape) < 1
            ):
                raise ValueError(f"Invalid crop of {r['id']}")
            original = np.loadtxt(expected_path, ndmin=2, usecols=range(7))
            if len(original) != end - start or not np.isfinite(original).all():
                raise ValueError("Invalid source SWC")
            numbered = original[:, 0].astype(np.int64)
            if (
                not np.array_equal(numbered, original[:, 0])
                or len(set(numbered.tolist())) != len(numbered)
                or min(numbered) < 1
            ):
                raise ValueError("Source SWC must have unique positive node IDs")
            ids = {node: i for i, node in enumerate(numbered)}
            if not np.array_equal(original[:, 6], original[:, 6].astype(np.int64)):
                raise ValueError("Invalid source parent IDs")
            parents = np.array(
                [-1 if k == -1 else ids[k] for k in original[:, 6].astype(np.int64)], dtype=np.int64
            )
            if np.sum(parents == -1) != 1 or np.any(parents >= np.arange(len(numbered))):
                raise ValueError("Native APP2 cache requires a single root and parent-before-child ordering")
            xyz = ((original[:, 2:5] + 0.5) * scale + off - 0.5) * spacing
            cached = data[start:end]
            if not (
                np.allclose(cached[:, :3], xyz, atol=1e-8, rtol=0.0)
                and np.array_equal(cached[:, 3], original[:, 5])
                and np.array_equal(cached[:, 4], numbered)
                and np.array_equal(cached[:, 5], parents)
            ):
                raise ValueError("Cached coordinates, radii, IDs or parent edges disagree with source file")
            seed = np.asarray(r["seed_um"], float)
            if (
                seed.shape != (3,)
                or not np.isfinite(seed).all()
                or abs(np.linalg.norm(xyz[parents < 0] - seed) - r["root_offset_um"]) > 0.001
            ):
                raise ValueError("APP2 root disagrees with registered soma metadata")
            q = np.array([[0, 0, 0], shape - 1])
            self.bounds.append(((q + 0.5) * scale + off - 0.5) * spacing)
            self.trees.append(Tree(cached))


def core(trees, cell, p, threshold, min_length):
    t = trees[cell]
    order = np.arange(len(t.x))
    keep = rooted_subset(order, t.parent, t.length, p, threshold, 32.0)
    remove_short(keep, order, t.parent, t.length, min_length)
    chosen = np.flatnonzero(keep)
    idx = np.full(len(keep), -1, "i")
    idx[chosen] = np.arange(len(chosen))
    pa = np.array([idx[t.parent[x]] if t.parent[x] >= 0 else -1 for x in chosen], "i")
    return t.x[chosen].copy(), pa, np.full(len(chosen), cell, "i"), chosen


def skeleton_samples(x, p):
    ch = np.flatnonzero(p >= 0)
    pa = p[ch]
    v = x[ch] - x[pa]
    n = np.maximum(1, np.ceil(np.linalg.norm(v, axis=1) / 1.25).astype("i"))
    ii = np.repeat(np.arange(len(ch)), n)
    t = (np.arange(len(ii)) - np.repeat(np.cumsum(n) - n, n) + 0.5) / n[ii]
    return np.r_[x, x[pa[ii]] + t[:, None] * v[ii]]


def graft(inputs, cell, state, src, score, threshold, run, sep, min_length, contact_distance):
    trees, records, bounds = inputs.trees, inputs.records, inputs.bounds
    x, pa, source_idx, source_nodes = state
    tree = trees[src]
    active_box = bounds[cell]
    inside = ((tree.x >= active_box[0] - 1e-6) & (tree.x <= active_box[1] + 1e-6)).all(1)
    usable = inside & (score > 0.1)
    if np.sum(tree.length[usable]) < run:
        return state
    # Avoid searching a remote traced component if it has no spatial overlap with the current target.
    lo = x.min(0) - contact_distance
    hi = x.max(0) + contact_distance
    near_box = ((tree.x >= lo) & (tree.x <= hi)).all(1) & inside
    if not near_box.any():
        return state
    # Native links only, with a sub-2.5 µm bridge at overlapping, aligned source/recipient traces.
    rows = np.flatnonzero(near_box)
    d, j = cKDTree(x).query(tree.x[rows], k=min(4, len(x)), distance_upper_bound=contact_distance)
    if len(x) == 1:
        d = d[:, None]
        j = j[:, None]
    rr, kk = np.nonzero(np.isfinite(d))
    if not len(rr):
        return state
    i, jj = rows[rr], j[rr, kk]
    axis = np.array([trees[s].tangent[n] for s, n in zip(source_idx, source_nodes)])
    alignment = np.abs(np.einsum("ij,ij->i", tree.tangent[i], axis[jj]))
    seed = np.asarray(records[cell]["seed_um"])
    # A donor may also reach the primary soma, where a single axis is undefined.
    at_soma = (np.linalg.norm(x[jj] - seed, axis=1) < 7.0) & (np.linalg.norm(tree.x[i] - seed, axis=1) < 7.0)
    agree = ((alignment > 0.68) & (score[i] > 0.12)) | at_soma
    if not agree.any():
        return state
    i, jj = i[agree], jj[agree]
    quality = d[rr[agree], kk[agree]] + 0.6 * (1 - alignment[agree])
    order = np.lexsort((quality, i))
    i = i[order]
    jj = jj[order]
    fst = np.r_[True, i[:-1] != i[1:]]
    i = i[fst]
    jj = jj[fst]
    index = cKDTree(skeleton_samples(x, pa))
    distance = index.query(tree.x)[0]
    unseen = (distance > sep) & inside & (score > threshold)
    if np.sum(tree.length[unseen]) < run:
        return state
    direction = tree.tangent[i]
    # At a true overlap the adjacent stretch also approaches the retained trace;
    # crossing in projection by itself cannot establish a connection.
    corridor = np.minimum(
        index.query(tree.x[i] + 4.5 * direction)[0], index.query(tree.x[i] - 4.5 * direction)[0]
    )
    check = (corridor < 2.45) | (np.linalg.norm(tree.x[i] - seed, axis=1) < 7.0)
    i, jj = i[check], jj[check]
    if not len(i):
        return state
    u = tree.cp
    v = tree.pa
    ok = inside[u] & inside[v]
    u = u[ok]
    v = v[ok]
    length = tree.length[u]
    cost = (0.22 + 1.3 * (-np.log(0.025 + 0.975 * score[u]))) * np.maximum(0.0001, length)
    mat = coo_matrix(
        (np.r_[cost, cost], (np.r_[u, v], np.r_[v, u])), shape=(len(inside), len(inside))
    ).tocsr()
    dist, up, _ = dijkstra(mat, indices=i, min_only=True, return_predecessors=True, limit=550)
    ordered = np.flatnonzero(np.isfinite(dist))
    ordered = ordered[np.argsort(dist[ordered], kind="stable")]
    up[up < 0] = -1
    child = ordered[up[ordered] >= 0]
    parent = up[child]
    assert np.all((tree.parent[child] == parent) | (tree.parent[parent] == child))
    edge = np.where(tree.parent[child] == parent, child, parent)
    le = np.zeros(len(inside))
    le[child] = tree.length[edge]
    sc = np.zeros(len(inside))
    sc[child] = score[edge]
    keep = rooted_subset(ordered, up, le, sc, threshold, 16.0)
    good = extend_novel(keep, ordered, up, le, distance, run, sep)
    remove_short(good, ordered, up, le, min_length)
    children = ordered[(up[ordered] >= 0) & good[ordered]]
    if len(children) == 0:
        return state
    has_child = np.zeros(len(inside), bool)
    has_child[up[children]] = True
    anchors = i[has_child[i]]
    prior = jj[has_child[i]]
    nearby = np.linalg.norm(tree.x[anchors] - x[prior], axis=1)
    # Coincident donor nodes may reuse an actual recipient point; every other transfer
    # is exported as a distinct provenance-tagged bounded connector.
    rows = np.r_[anchors[nearby >= 1e-7], children]
    record_idx = np.full(len(inside), -1, "i")
    record_idx[anchors] = prior
    record_idx[rows] = np.arange(len(rows)) + len(x)
    new_parent = np.r_[prior[nearby >= 1e-7], record_idx[up[children]]]
    assert (new_parent >= 0).all() and np.all(new_parent < record_idx[rows])
    return (
        np.vstack((x, tree.x[rows])),
        np.r_[pa, new_parent],
        np.r_[source_idx, np.full(len(rows), src, "i")],
        np.r_[source_nodes, rows],
    )


def decode_cell(inputs, cell, config, directory):
    scoremat, offsets, trees, records, bounds, spacing = (
        inputs.scoremat,
        inputs.offsets,
        inputs.trees,
        inputs.records,
        inputs.bounds,
        inputs.spacing,
    )
    ranges = scoremat.indptr[cell : cell + 2]
    where = scoremat.indices[ranges[0] : ranges[1]]
    prob = scoremat.data[ranges[0] : ranges[1]]
    dense = np.zeros(offsets[-1], "f")
    dense[where] = prob
    by_source = np.searchsorted(offsets, where, side="right") - 1
    # Prefer donors providing real, consistently supported cable in the target crop.
    mass = np.zeros(len(records))
    for s in np.unique(by_source):
        j = where[by_source == s] - offsets[s]
        p = dense[offsets[s] + j]
        t = trees[s]
        ok = ((t.x[j] >= bounds[cell][0]) & (t.x[j] <= bounds[cell][1])).all(1)
        mass[s] = np.sum(t.length[j[ok]] * np.maximum(0, p[ok] - 0.24))
    rank = np.argsort(-mass, kind="stable")
    th, other, run, sep, min_length, nsrc = config
    state = core(trees, cell, dense[offsets[cell] : offsets[cell + 1]], th, min_length)
    ncore = len(state[0])
    used = []
    for s in rank[:nsrc]:
        if s == cell:
            continue
        if mass[s] < 5:
            break
        count = len(state[0])
        state = graft(
            inputs, cell, state, s, dense[offsets[s] : offsets[s + 1]], other, run, sep, min_length, 2.35
        )
        if len(state[0]) > count:
            used.append(int(s))
    x, pa, src, node = state
    n = len(x)
    assert pa[0] == -1 and np.all(pa[1:] >= 0) and np.all(pa[1:] < np.arange(1, n))
    cid = records[cell]["id"]
    r = records[cell]
    xyzn = local(x, r, spacing)
    radial = np.array(
        [
            trees[s].rad[ii] * np.cbrt(np.prod(records[s]["scale"]) / np.prod(r["scale"]))
            for s, ii in zip(src, node)
        ]
    )
    swc = np.column_stack(
        (np.arange(1, n + 1), np.r_[1, np.full(n - 1, 3)], xyzn, radial, np.where(pa >= 0, pa + 1, -1))
    )
    folder = directory
    np.savetxt(
        folder / (cid + ".swc"),
        swc,
        fmt=["%d", "%d", "%.8f", "%.8f", "%.8f", "%.6f", "%d"],
        header="v0.84 native APP2 multi-crop branch allocation, original target crop XYZ",
    )
    ch = np.arange(1, n)
    cross = src[ch] != src[pa[ch]]
    if np.any(cross):
        gap = np.linalg.norm(x[ch[cross]] - x[pa[ch[cross]]], axis=1)
    else:
        gap = np.array([0.0])
    assert gap.max() <= 2.350001
    input_ids = np.array([trees[s].ids[a] for s, a in zip(src, node)])
    np.savez_compressed(
        folder / "maps" / (cid + ".npz"),
        source_index=src,
        source_id=input_ids,
        output_parent_index=pa,
        connector_child=ch[cross],
    )
    return dict(
        id=cid,
        source_index=cell,
        n=n,
        core_nodes=ncore,
        donors=used,
        added=n - ncore,
        bridges=int(cross.sum()),
        max_bridge_um=float(gap.max()),
        sha256=sha(folder / (cid + ".swc")),
    )


def audit_export(inputs, cell, swc_file, map_file):
    """Check the exported tree against native, registered APP2 nodes and parent edges."""
    row = inputs.records[cell]
    swc = np.loadtxt(swc_file, ndmin=2)
    with np.load(map_file, allow_pickle=False) as mapped:
        sources = mapped["source_index"]
        native_ids = mapped["source_id"]
        parents = mapped["output_parent_index"]
        bridge_children = mapped["connector_child"]
    n = len(swc)
    if (
        swc.shape != (n, 7)
        or n < 1
        or not np.isfinite(swc).all()
        or any(
            a.shape != (n,) or not np.issubdtype(a.dtype, np.integer) for a in (sources, native_ids, parents)
        )
        or sources.min() < 0
        or sources.max() >= len(inputs.records)
    ):
        raise ValueError("Invalid source mapping or SWC")
    ids = swc[:, 0]
    if not (
        parents[0] == -1
        and (parents[1:] >= 0).all()
        and (parents[1:] < np.arange(1, n)).all()
        and np.all((ids >= 1) & (ids == np.floor(ids)))
        and len(np.unique(ids)) == n
        and np.array_equal(swc[:, 6], np.where(parents >= 0, ids[parents], -1))
    ):
        raise ValueError("Expected a single root with unique, topologically ordered output IDs")
    target = inputs.trees[cell]
    if sources[0] != cell or native_ids[0] != target.ids[target.root]:
        raise ValueError("Target APP2 soma root was replaced")
    xyz = ((swc[:, 2:5] + 0.5) * row["scale"] + row["offset"] - 0.5) * inputs.spacing
    if not np.all((xyz >= inputs.bounds[cell][0] - 0.00001) & (xyz <= inputs.bounds[cell][1] + 0.00001)):
        raise ValueError(f"Outside the registered crop of {row['id']}")
    max_error = 0.0
    for source in np.unique(sources):
        tree = inputs.trees[source]
        ix = np.flatnonzero(sources == source)
        idx = tree.id_index
        try:
            original = np.array([idx[i] for i in native_ids[ix]], int)
        except KeyError as exc:
            raise ValueError("Unknown APP2 source node") from exc
        max_error = max(max_error, float(np.linalg.norm(xyz[ix] - tree.x[original], axis=1).max(initial=0.0)))
        radii = tree.rad[original] * np.cbrt(np.prod(inputs.records[source]["scale"]) / np.prod(row["scale"]))
        if not np.allclose(swc[ix, 5], radii, atol=1e-6, rtol=0):
            raise ValueError("APP2 radii differ from the registered source")
        same = (ix != 0) & (sources[parents[ix]] == source)
        i = original[same]
        j = np.array([idx[v] for v in native_ids[parents[ix[same]]]], int)
        if not np.all((tree.parent[i] == j) | (tree.parent[j] == i)):
            raise ValueError("Intra-source edge has no original APP2 parent-child relationship")
    if max_error > 1e-6:
        raise ValueError("Exported position shifts the native APP2 centerline")
    children = np.arange(1, n)
    cross = children[sources[children] != sources[parents[children]]]
    if not np.array_equal(bridge_children, cross):
        raise ValueError("Inter-source bridge missing from the node map")
    longest = float(np.linalg.norm(xyz[cross] - xyz[parents[cross]], axis=1).max(initial=0.0))
    if longest > 2.350001:
        raise ValueError("A transfer bridges more than 2.35 micrometers")
    return dict(
        nodes=n,
        native_edges=n - 1 - len(cross),
        bridge_edges=len(cross),
        max_bridge_um=longest,
        max_node_displacement_um=max_error,
        map_sha256=sha(map_file),
    )


def _init_worker(inputs, config, stage):
    global _worker_inputs, _worker_config, _worker_stage
    _worker_inputs, _worker_config, _worker_stage = inputs, config, stage


def _decode_worker(cell):
    info = decode_cell(_worker_inputs, cell, _worker_config, _worker_stage)
    cid = info["id"]
    info["source_audit"] = audit_export(
        _worker_inputs, cell, _worker_stage / (cid + ".swc"), _worker_stage / "maps" / (cid + ".npz")
    )
    return info


def run_base(cache_dir, config, output_dir, workers=8):
    """Run the donor decoder from an aligned native-edge scoring cache into a fresh directory."""
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context
    from tempfile import TemporaryDirectory

    cache = Path(cache_dir).resolve(strict=True)
    out = Path(output_dir).absolute()
    if out.exists() or out.is_symlink():
        raise FileExistsError(out)
    if not isinstance(workers, int) or workers < 1:
        raise ValueError("Expected a positive worker count")
    if (
        len(config) != 6
        or not np.isfinite(config).all()
        or not all(0 < x < 1 for x in config[:2])
        or not all(x > 0 for x in config[2:5])
        or not isinstance(config[5], int)
        or config[5] < 1
    ):
        raise ValueError(
            "Expected core and donor probability thresholds, novel run, separation, minimum tip length and maximum source count"
        )
    inputs = NativeInputs(cache)
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent, prefix=".app2-native-") as work:
        stage = Path(work) / "result"
        (stage / "maps").mkdir(parents=True)
        if workers == 1:
            rows = []
            for i in range(len(inputs.records)):
                item = decode_cell(inputs, i, config, stage)
                cid = item["id"]
                item["source_audit"] = audit_export(
                    inputs, i, stage / (cid + ".swc"), stage / "maps" / (cid + ".npz")
                )
                rows.append(item)
        else:
            # The immutable per-section geometry and sparse scores are shared copy-on-write.
            with ProcessPoolExecutor(
                max_workers=min(workers, len(inputs.records)),
                mp_context=get_context("fork"),
                initializer=_init_worker,
                initargs=(inputs, config, stage),
            ) as pool:
                rows = list(pool.map(_decode_worker, range(len(inputs.records))))
        report = {
            "config": config,
            "cache_manifest": str(cache / "manifest.json"),
            "cache_sha": sha(cache / "manifest.json"),
            "method_sha": sha(__file__),
            "cells": rows,
        }
        (stage / "manifest.json").write_text(json.dumps(report, indent=1) + "\n")
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        stage.rename(out)
    return report
