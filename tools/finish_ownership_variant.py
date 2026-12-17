"""Finish the spatial 0.84 reach2 export with frozen q04 and production morphology stages."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
from numba import njit
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree

from algorithms.tracing.native_app2 import skeleton_samples
from tools import run_p115_section
from tools.run_neighbor_extension import load_transfer
from tools.strict_app2_section import ROOT, read, sha
from pipeline.assets import models as model_root, verify
ROUTES = ROOT / "pipeline/terminal"
WEIGHTS = model_root() / "terminal"
SOURCES = {"0.84": ("app2", "neighbor")}

def filter_cell(index):
    cid = rows[index]["id"]
    path = source / (cid + ".swc")
    input_digest = sha(path)
    raw_features(index)
    neural_features(index)
    tree, sw = transfer.swc_tree(path, rows[index])
    with np.load(stage / "nn_features" / (cid + ".npz")) as features:
        x, tails = terminal_items(tree, features["features"].astype("f"))
    scores = regressor.predict(x) if tails else np.empty(0)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite terminal scores for {cid}")
    keep = np.ones(len(sw), bool)
    removed = np.flatnonzero(scores < 0.04)
    for i in removed:
        keep[tails[i]] = False
    dest = stage / "swc" / path.name
    np.savetxt(dest, sw[keep], fmt=["%d", "%d", "%.8f", "%.8f", "%.8f", "%.5f", "%d"])
    _, check = transfer.swc_tree(dest, rows[index])
    if len(check) != keep.sum() or not np.array_equal(
        np.loadtxt(dest, ndmin=2), sw[keep]
    ):
        raise ValueError(f"q04 disconnected or changed retained nodes for {cid}")
    return dict(
        id=cid,
        input_sha256=input_digest,
        sha256=sha(dest),
        suffixes=len(tails),
        suffixes_below_q04=len(removed),
        removed_ids=sw[~keep, 0].astype(int).tolist(),
    )


def q04(section, graph_source, ext, directory, variant, workers):
    verify("terminal/")
    global rows, source, stage, transfer, raw_features, neural_features, terminal_items, regressor
    stage = directory
    source = ext / "reach2"
    rows = read(section / "input/cells.json")
    ids = [r["id"] for r in rows]
    graph = graph_source / "graph"
    base = section / "model/swc"
    if ids != [r["id"] for r in read(graph / "inputs.json")] or len(set(ids)) != len(
        ids
    ):
        raise ValueError("Different row order in graph and registered cells")
    manifest = read(ext / "manifest.json")
    score_file = graph_source / "final/geometry_prob.npy"
    tree_manifest = read(graph_source / "final/manifest.json")
    if (
        manifest["version"] != variant
        or tuple(manifest["candidates"]) != SOURCES[variant]
        or manifest["tree_manifest_sha256"] != sha(graph_source / "final/manifest.json")
        or [r["id"] for r in tree_manifest["cells"]] != ids
        or manifest["scores_sha256"] != sha(score_file)
        or manifest["weights"] != tree_manifest["weights"]
        or set(ids) != set(manifest["counts"])
        or {p.stem for p in source.glob("*.swc")} != set(ids)
    ):
        raise ValueError(
            "Misaligned inputs, incomplete extension, or change to frozen scores"
        )
    for r, record in zip(rows, tree_manifest["cells"]):
        cid = r["id"]
        if record["id"] != cid or sha(base / (cid + ".swc")) != record["swc_sha256"]:
            raise ValueError(f"Different base tree for {cid}")
        entries = read(ext / "audit" / (cid + ".json"))["reach2"]
        if len(entries) != manifest["counts"][cid][0] or any(
            e["source"] not in SOURCES[variant] for e in entries
        ):
            raise ValueError(f"Invalid branch provenance for {cid}")
    transfer = load_transfer()
    transfer.PITCH = np.array(read(section / "input/section.json")["spacing_xyz"])
    transfer.CELLS = rows
    for sub in ("swc", "raw_features", "nn_features"):
        (stage / sub).mkdir()
    (stage / "extension").symlink_to(ext)
    optics = section / "optical"
    with np.load(optics / "medium.npz") as med:
        cloud = med["xyz"]
        shape = med["shape_xyz"]
        voxel_keys = med["source_key"]
        contrast = med["contrast"]
        degree = (
            med["degree"]
            if "degree" in med
            else np.bincount(med["edge"].ravel(), minlength=len(cloud))
        )
    optical_tree = cKDTree(cloud)
    coordinates = np.load(graph / "graph.npz")["xyz_um"]
    rid = np.load(graph / "routes.npz")["ids"]
    prob = np.load(score_file, mmap_mode="r")
    if (
        rid.shape != prob.shape
        or len(rid) != len(coordinates)
        or not np.isfinite(prob).all()
    ):
        raise ValueError("Invalid probability table")
    i, j = np.nonzero((rid >= 0) & (prob > 0))
    post = csr_matrix(
        (prob[i, j].astype("f4"), (i, rid[i, j])), shape=(len(rid), len(ids))
    ).tocsc()
    samples = []
    for r in rows:
        t, _ = transfer.swc_tree(base / (r["id"] + ".swc"), r)
        samples.append(skeleton_samples(t.x, t.parent))
    ctx = transfer.bind(ROUTES / "trajectory.py", ["contexts"], dict(np=np, njit=njit))[
        "contexts"
    ]
    common = dict(
        np=np,
        Path=Path,
        cKDTree=cKDTree,
        swc_tree=transfer.swc_tree,
        ids=ids,
        cohort=rows,
        SEED=np.array([r["seed_um"] for r in rows]),
        contexts=ctx,
        SOURCE=source,
    )
    raw = transfer.bind(
        ROUTES / "h5_filter.py",
        ["gray", "normal", "feat_one"],
        dict(
            **common,
            H5=np.load(optics / "image.npy", mmap_mode="r"),
            SH=shape,
            CC=voxel_keys,
            V0=contrast,
            DEG=degree,
            SKDT=optical_tree,
            PITCH=np.array(read(optics / "pool.json")["pooled_pitch_um_xyz"]),
            REFSK=[cKDTree(s) for s in samples],
            BASE_P=np.vstack(samples),
            BASE_ID=np.repeat(np.arange(len(ids)), [len(s) for s in samples]),
            GRID=cKDTree(coordinates),
            PPOST=post,
            SEEDS=cKDTree(common["SEED"]),
            OUT=stage / "raw_features",
        ),
    )
    logits = np.load(optics / "logit.npy", mmap_mode="r")
    if len(logits) != len(cloud) or not np.isfinite(logits).all():
        raise ValueError("Unregistered optical logits")
    raw_features = raw["feat_one"]
    neural_features = transfer.bind(
        ROUTES / "h5_nn_features.py",
        ["cell"],
        dict(
            **common,
            CLOUD=optical_tree,
            LOGIT=logits,
            RIDGES=[
                (cKDTree(cloud[logits > k]), cloud[logits > k]) for k in (-6, -1, 2)
            ],
            normal=raw["normal"],
            OLD=stage / "raw_features",
            NEW=stage / "nn_features",
        ),
    )["cell"]
    terminal_items = transfer.bind(
        ROUTES / "terminal_h5.py",
        ["items"],
        dict(np=np, BASEMODEL=joblib.load(WEIGHTS / "h5_nn.joblib")),
    )["items"]
    regressor = joblib.load(WEIGHTS / "single_terminal.joblib")
    with ProcessPoolExecutor(workers, mp_context=get_context("fork")) as pool:
        records = list(pool.map(filter_cell, range(len(rows))))
    audit = dict(
        variant=variant,
        base=str(base),
        scores_sha256=manifest["scores_sha256"],
        threshold=0.04,
        weights=manifest["weights"],
        q04_models={
            n: sha(WEIGHTS / n) for n in ["h5_nn.joblib", "single_terminal.joblib"]
        },
        source_manifest=str(ext / "manifest.json"),
        source_manifest_sha256=sha(ext / "manifest.json"),
        routines=transfer.used,
        cells=records,
    )
    (stage / "audit.json").write_text(json.dumps(audit, indent=1))


def main(variant, args):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args(args)
    bundle = read(a.bundle)
    if bundle["variant"] != variant or a.workers < 1:
        raise ValueError("Wrong variant or worker count")
    sec, scored, ext = [
        Path(bundle[k]).resolve(strict=True)
        for k in ["section", "scored_section", "extension"]
    ]
    from tools.ownership_rank_inference import validate_scored_section
    validate_scored_section(scored, variant)
    anchor = read(ext / "manifest.json")
    if anchor["version"] != variant or tuple(anchor["candidates"]) != SOURCES[variant]:
        raise ValueError("Expected only repaired mask APP2 and neighborhood tracing")
    if sec.joinpath("neighbor/swc").resolve() != Path(anchor["source_directories"]["neighbor"]).resolve():
        raise ValueError("Terminal fork evidence differs from audited neighborhood traces")
    approved = anchor["neighbor_sha256"]
    for row in read(sec / "input/cells.json"):
        cid = row["id"]
        if Path(row["input"]).resolve() != (scored / "trace" / cid / "app2.swc").resolve():
            raise ValueError(f"Unregistered primary tree used for terminal checks: {cid}")
        donor = sec / "neighbor/swc" / (cid + ".swc")
        if donor.is_file() != (cid in approved) or (cid in approved and sha(donor) != approved[cid]):
            raise ValueError(f"Changed neighborhood evidence for {cid}")
    out = a.output.resolve()
    out.mkdir(exist_ok=True, parents=True)
    dest = out / "q04"
    binding = dict(
        bundle=sha(a.bundle),
        section=sha(sec / "input/cells.json"),
        source=sha(ext / "manifest.json"),
        model=sha(scored / "final/manifest.json"),
    )
    bindfile = out / "variant.json"
    if bindfile.exists():
        if read(bindfile) != binding:
            raise ValueError("Output belongs to different frozen inputs")
    else:
        with bindfile.open("x") as f:
            json.dump(binding, f)
    if dest.exists():
        prior = read(dest / "audit.json")
        models = prior["q04_models"]
        if (
            prior["variant"] != variant
            or prior["scores_sha256"] != sha(scored / "final/geometry_prob.npy")
            or prior["source_manifest_sha256"] != binding["source"]
            or any(sha(WEIGHTS / name) != models[name] for name in ("h5_nn.joblib", "single_terminal.joblib"))
        ):
            raise ValueError("Stored q04 export uses different inputs or models")
        for record in prior["cells"]:
            name = record["id"] + ".swc"
            if record["input_sha256"] != sha(ext / "reach2" / name) or record["sha256"] != sha(dest / "swc" / name):
                raise ValueError(f"Stored q04 input or output changed for {name}")
    else:
        with TemporaryDirectory(dir=out, prefix=".q04-") as work:
            stage = Path(work) / "result"
            stage.mkdir()
            q04(sec, scored, ext, stage, variant, a.workers)
            stage.rename(dest)
    return run_p115_section.main(
        [
            "--section",
            str(sec),
            "--q04",
            str(dest),
            "--output",
            str(out),
            "--workers",
            str(a.workers),
        ], body_manifest=scored / "final/manifest.json"
    )
