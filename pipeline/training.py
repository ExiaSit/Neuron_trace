"""Rebuild manual supervision or replay feature banks and fit the geometry ensemble."""

import argparse
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch.nn import functional as F

from pipeline.assets import digest
from pipeline.geometry.run_models import ends, sample_edges
from pipeline.geometry.train_rank import Rank
from tools.mask_neighbor_section import validate_features
from tools.strict_app2_section import read, save


def inside(points, box):
    box = np.asarray(box, float)
    if box.shape != (2, 3) or not np.isfinite(box).all() or np.any(box[1] < box[0]):
        raise ValueError("Expected a finite global XYZ box [min,max] in micrometers")
    return ((points >= box[0] - 1e-8) & (points <= box[1] + 1e-8)).all(1)


def manual_bank(section, refs, base, out):
    """One independent competition graph. Manual traces are in physical world units."""
    graph = section / "graph"
    model = section / "model"
    validate_features(graph, model)
    order = np.array([int(r["id"]) for r in read(graph / "inputs.json")])
    xyz = np.load(graph / "graph.npz")["xyz_um"]
    slots = np.load(graph / "routes.npz")["ids"]
    best = np.full(len(xyz), np.inf)
    second = best.copy()
    owner = np.full(len(xyz), -1)
    sources = {}
    for ref in refs:
        cid = int(ref["cell_id"])
        if cid in sources:
            raise ValueError("Duplicate manual ID")
        path = base / ref["manual_um"]
        sw = np.loadtxt(path, usecols=range(7), ndmin=2)
        if (
            not np.isfinite(sw).all()
            or not np.equal(sw[:, [0, 6]], np.floor(sw[:, [0, 6]])).all()
        ):
            raise ValueError("Invalid manual SWC")
        p, c = ends(sw)
        q, e, _, length = sample_edges(sw[:, 2:5], p, c, 0.75, mid=True)
        q = q[length[e] > 0]
        valid = np.ones(len(xyz), bool)
        if "bbox_um" in ref:
            q = q[inside(q, ref["bbox_um"])]
            valid = inside(xyz, ref["bbox_um"])
        sources[cid] = digest(path)
        if not len(q):
            continue
        idx = np.flatnonzero(valid & inside(xyz, [q.min(0) - 3.1, q.max(0) + 3.1]))
        dist = cKDTree(q).query(xyz[idx], distance_upper_bound=3.1)[0]
        wins = dist < best[idx]
        i = idx[wins]
        second[idx] = np.minimum(second[idx], dist)
        second[i] = best[i]
        best[i] = dist[wins]
        owner[i] = cid
    ix = np.flatnonzero((best <= 2.0) & (second > best + 0.75))
    assigned = owner[ix]
    candidates = slots[ix]
    mask = candidates >= 0
    matches = mask & (order[candidates] == assigned[:, None])
    y = np.where(matches.any(1), matches.argmax(1), -1)
    out.mkdir(parents=True)
    np.savez(out / "labels.npz", vertex=ix, owner=assigned, y=y, mask=mask)
    banks = [
        np.load(model / "graph_view/features.npy", mmap_mode="r"),
        np.load(model / "continuity/features.npz")["feats"],
        np.load(model / "lift_features.npy", mmap_mode="r"),
    ]
    np.save(
        out / "fit_features.npy",
        np.concatenate([b[ix] for b in banks], axis=2).astype("f2"),
    )
    save(
        out / "sources.json",
        dict(manual=sources, policy=digest(model / "mask_input_policy.json")),
    )


def arrays(folder):
    with np.load(folder / "labels.npz", allow_pickle=False) as z:
        m, y, c = z["mask"], z["y"], z["owner"]
    x = np.load(folder / "fit_features.npy", mmap_mode="r")
    n = len(y)
    if (
        x.shape != (n, 12, 36)
        or m.shape != (n, 12)
        or c.shape != (n,)
        or y.shape != (n,)
        or m.dtype.kind != "b"
        or y.dtype.kind != "i"
        or c.dtype.kind not in "iu"
        or np.any((y < -1) | (y >= 12))
        or not np.isfinite(x).all()
    ):
        raise ValueError("Invalid geometry bank")
    valid = np.flatnonzero(y >= 0)
    if not m[valid, y[valid]].all():
        raise ValueError("Label refers to an absent candidate")
    return x, m, y.astype(np.int64), c


def partitions(cfg, base, output):
    data = {}
    used = set()
    seen_ids = set(map(int, cfg.get("test_ids", [])))
    receipts = {}
    for split in ("train", "val"):
        banks = []
        ids = set()
        receipts[split] = []
        for i, row in enumerate(cfg[split]):
            section = (base / row.get("bank", row.get("section", ""))).resolve()
            if section in used:
                raise ValueError("Repeated section or bank")
            used.add(section)
            folder = section
            if "bank" not in row:
                folder = output / split / str(i)
                refs = row["references"]
                manual_bank(section, refs, base, folder)
                ids.update(int(r["cell_id"]) for r in refs)
            bank = arrays(folder)
            ids.update(map(int, np.unique(bank[3])))
            banks.append(bank)
            receipts[split].append(
                {f: digest(folder / f) for f in ("fit_features.npy", "labels.npz")}
            )
        if not banks or not ids or seen_ids.intersection(ids):
            raise ValueError(
                "Empty split or overlapping cell IDs across train, val and test"
            )
        seen_ids.update(ids)
        data[split] = tuple(np.concatenate(a) for a in zip(*banks))
    save(output / "sources.json", receipts)
    return data["train"], data["val"]


def train(cfg, base, output):
    (x, m, y, c), (vx, vm, vy, vc) = partitions(cfg, base, output)
    fit = np.flatnonzero(y >= 0)
    cells, n = np.unique(c[fit], return_counts=True)
    if not len(fit) or not len(vy):
        raise ValueError("No positive training rows or no validation rows")
    print(
        "Fit cells, fit rows, validation rows:",
        len(cells),
        len(fit),
        len(vy),
        flush=True,
    )
    seeds = [250115, 250116]
    out = output / "geometry"
    out.mkdir()
    dev = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(4)
    w = 1.0 / n[np.searchsorted(cells, c[fit])]
    w /= w.sum()
    history = {}
    weights = {}
    seen = np.zeros(y.shape, bool)
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        net = Rank(x.shape[-1]).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=0.0008)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 1800, eta_min=0.0001)
        best = -1
        history[seed] = []
        for step in range(1, 1801):
            batch = rng.choice(fit, 384, p=w)
            seen[batch] = True
            z = net(
                torch.as_tensor(x[batch].astype("f"), device=dev),
                torch.as_tensor(m[batch], device=dev),
            )
            loss = F.cross_entropy(z, torch.as_tensor(y[batch], device=dev))
            assert torch.isfinite(loss)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 3.0)
            opt.step()
            sched.step()
            if step % 200:
                continue
            with torch.inference_mode():
                pred = np.concatenate(
                    [
                        net(
                            torch.as_tensor(vx[j : j + 1024].astype("f"), device=dev),
                            torch.as_tensor(vm[j : j + 1024], device=dev),
                        )
                        .argmax(1)
                        .cpu()
                        .numpy()
                        for j in range(0, len(vy), 1024)
                    ]
                )
            acc = float(np.mean(pred == vy))
            history[seed].append([step, acc])
            if acc > best:
                best = acc
                f = out / f"geometry_{seed}.pt"
                torch.save(net.state_dict(), f)
        weights[f.name] = digest(f)
        print(seed, best, flush=True)
    assert set(c[seen]) == set(cells)
    save(
        output / "training.json",
        dict(
            features=x.shape[-1],
            seeds=seeds,
            weights=weights,
            history=history,
            training_ids=cells.tolist(),
            validation_ids=np.unique(vc).tolist(),
            train_rows=len(fit),
            val_rows=len(vy),
            sources_sha256=digest(output / "sources.json"),
        ),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    path = parser.parse_args(argv).config.resolve()
    cfg = read(path)
    output = path.parent / cfg["output"]
    output.mkdir(exist_ok=False, parents=True)
    train(cfg, path.parent, output)
    return 0
