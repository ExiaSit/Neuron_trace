"""Extend frozen ownership trees with the registered donor sources for the spatial 0.84."""

import argparse
import importlib.util
import json
import multiprocessing
import shutil
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from tools.strict_app2_section import ROOT, read, sha
TRANSFER = ROOT/"pipeline/terminal/transfer.py"
EXTENSION = TRANSFER.parent/"source_extension.py"
CONFIG = {"reach2": (0.48, 0.40, 0.32, 8.0, 0.34)}
DONORS = ("app2", "neighbor")


def load_transfer():
    spec = importlib.util.spec_from_file_location("registered_transfer", TRANSFER)
    transfer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(transfer)
    return transfer


def extend_target(index):
    cid = context["ids"][index]
    result_id, counts = context["cell"](index)
    if result_id != cid:
        if result_id != {}:
            raise ValueError(f"Unexpected extension result for {cid}")
        shutil.copyfile(
            context["BASE"] / f"{cid}.swc", context["OUT"] / "reach2" / f"{cid}.swc"
        )
        (context["OUT"] / "audit" / f"{cid}.json").write_text('{"reach2":[]}')
        counts = {"reach2": [0, 0]}
    return cid, counts["reach2"]


def extend(
    section, evidence, output, target_ids, workers, *, variant="0.84"
):
    global context
    meta = read(section / "input/section.json")
    if meta != read(evidence / "input/section.json"):
        raise ValueError(
            "Neighborhood evidence and strict tree must use the same section frame"
        )
    rows = read(section / "graph/inputs.json")
    ids = [r["id"] for r in rows]
    targets = set(ids) if target_ids is None else set(target_ids)
    if not targets or not targets.issubset(ids):
        raise ValueError(
            f"Missing target IDs in strict trees: {targets.difference(ids)}"
        )
    from tools.ownership_rank_inference import validate_scored_section
    validate_scored_section(section, variant)
    manifest = read(section / "final/manifest.json")
    records = {r["id"]: r for r in manifest["cells"]}
    raw = {r["id"]: r for r in read(evidence / "input/cells.json")}
    states = read(evidence / "neighbor/availability.json")["per_target"]
    neighbors = evidence / "neighbor/swc"
    base = section / "final/swc"
    neighbors_dir = {"neighbor": neighbors}
    donors = DONORS
    neighbor_hashes = {}
    if Path(manifest["graph"]).resolve() != section / "graph" or set(ids) != set(
        records
    ):
        raise ValueError("Frozen scores and strict section registry disagree")
    for name, expected in manifest["weights"].items():
        if sha(Path(manifest["weights_dir"]) / name) != expected:
            raise ValueError("Frozen checkpoint digest mismatch")
    for row in rows:
        cid = row["id"]
        if any(
            raw[cid][key] != row[key]
            for key in ("offset", "scale", "image", "shape_zyx")
        ):
            raise ValueError(f"Coordinate frame mismatch for {cid}")
        if (
            # The section root may be the section archive symlink. Resolve that
            # prefix only; retain the exact per-cell path and frozen hashes.
            len(Path(row["input"]).parts) < 4
            or Path(row["input"]).parents[2].resolve(strict=True) != section
            or Path(row["input"]).parts[-3:] != ("trace", cid, "app2.swc")
            or sha(base / f"{cid}.swc") != records[cid]["swc_sha256"]
        ):
            raise ValueError(f"Frozen tree mismatch for {cid}")
        if cid not in targets:
            continue
        if sha(row["input"]) != records[cid]["source_sha256"]:
            raise ValueError(f"Native APP2 changed for {cid}")
        path = neighbors / f"{cid}.swc"
        if states[cid] == "available":
            from tools.mask_neighbor_section import validate_neighbor
            validate_neighbor(evidence / "neighbor", cid, row)
            receipt = read(evidence / "neighbor/states" / f"{cid}.json")
            digest = sha(path)
            if (
                digest != receipt["sha256"]
                or receipt["id"] != cid
                or receipt["status"] != "available"
            ):
                raise ValueError(f"Unverified neighborhood APP2 for {cid}")
            neighbor_hashes[cid] = digest
        elif states[cid] != "omitted" or path.exists():
            raise ValueError(f"Invalid neighborhood availability for {cid}")

    medial = evidence / "optical/medial_inband.npz"
    if not medial.is_file():
        medial = evidence / "optical/medial.npz"
    transfer = load_transfer()
    transfer.CELLS = [
        dict(r, skeleton_mask=raw[r["id"]].get("skeleton_mask")) for r in rows
    ]
    transfer.PITCH = np.asarray(meta["spacing_xyz"])
    grid = cKDTree(np.load(section / "graph/graph.npz")["xyz_um"])
    routes = np.load(section / "graph/routes.npz")["ids"]
    score_file = section / "final/geometry_prob.npy"
    prob = np.load(score_file).astype("f4")
    if (
        routes.shape != prob.shape
        or len(routes) != grid.n
        or not np.isfinite(prob).all()
    ):
        raise ValueError("Invalid frozen probability table")
    i, j = np.nonzero((routes >= 0) & (prob > 0))
    post = csr_matrix((prob[i, j], (i, routes[i, j])), shape=(len(routes), len(ids)))
    if not np.allclose(post.sum(1), 1, atol=0.003):
        raise ValueError("Probability normalization mismatch")
    for sub in ("reach2", "audit"):
        (output / sub).mkdir()
    # Re-score candidates only on the rooted, eligible part of either donor.
    from algorithms.tracing.foreign_soma import guard
    original_nodes = transfer.nodes
    def donor_nodes(path, i):
        a, xyz, p, c = original_nodes(path, i)
        if Path(path).parent != base:
            row = rows[i]
            eligible, _ = guard(a, row, records[row["id"]]["foreign_bodies"])
            if not eligible.all():
                a, xyz = a[eligible], xyz[eligible]
                p, c = transfer.ends(a)
        return a, xyz, p, c
    context = transfer.bind(
        EXTENSION,
        ["sample_tree", "interp_tree", "propose", "cell"],
        dict(
            np=np,
            Path=Path,
            cKDTree=cKDTree,
            json=json,
            dijkstra=dijkstra,
            coo_matrix=coo_matrix,
            BASE=base,
            OUT=output,
            DIRS=neighbors_dir,
            DONORS=donors,
            ids=ids,
            cohort=rows,
            nodes=donor_nodes,
            native=grid,
            post=post,
            top=post.max(axis=1).toarray().ravel(),
            mask=cKDTree(
                transfer.mask_points()
            ),
            nn=cKDTree(np.load(medial)["xyz"]),
            rawkd=cKDTree(np.load(evidence / "optical/medium.npz")["xyz"]),
            MODES=CONFIG,
            OFFSETS=np.array(
                [
                    [0, 0, 0],
                    [1, 0, 0],
                    [-1, 0, 0],
                    [0, 1, 0],
                    [0, -1, 0],
                    [0, 0, 1],
                    [0, 0, -1],
                ]
            ),
        ),
    )
    samples = []
    for idx, cid in enumerate(ids):
        a, x, p, c = transfer.nodes(base / f"{cid}.swc", idx)
        samples.append(
            np.vstack([x, context["sample_tree"](a, x, p, c, 1.25)]).astype("f4")
        )
    points = np.vstack(samples)
    context.update(
        globalq=points,
        owners=np.repeat(np.arange(len(ids)), [len(v) for v in samples]),
        global_tree=cKDTree(points),
    )
    with ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("fork")
    ) as pool:
        counts = dict(
            pool.map(
                extend_target, (idx for idx, cid in enumerate(ids) if cid in targets)
            )
        )
    audit = dict(
        version=variant,
        document=meta["document"],
        section=str(section),
        evidence=str(evidence),
        weights_dir=manifest["weights_dir"],
        weights=manifest["weights"],
        scores_file=str(score_file),
        scores_sha256=sha(score_file),
        tree_manifest_sha256=sha(section / "final/manifest.json"),
        neighbor_sha256=neighbor_hashes,
        competition_trees=len(ids),
        candidates=donors,
        source_directories={k: str(v) for k, v in neighbors_dir.items()},
        config=CONFIG,
        routines=transfer.used,
        counts=counts,
    )
    (output / "manifest.json").write_text(json.dumps(audit, indent=2))


def main(args=None, *, variant="0.84"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section", type=Path, required=True, help="Registered section with scored base trees for 0.84"
    )
    parser.add_argument(
        "--evidence",
        type=Path,
        required=True,
        help="Registered neighborhood and optical input directory",
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New output directory"
    )
    parser.add_argument(
        "--ids-file",
        type=Path,
        help="JSON list of target IDs; default: every strict tree",
    )
    parser.add_argument("--workers", type=int, default=4)
    options = parser.parse_args(args)
    ids = [str(cid) for cid in read(options.ids_file)] if options.ids_file else None
    out = options.output.resolve()
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=out.name + "-") as tmp:
        staging = Path(tmp) / "result"
        staging.mkdir()
        extend(
            options.section.resolve(),
            options.evidence.resolve(),
            staging,
            ids,
            options.workers,
            variant=variant,
        )
        staging.rename(out)
    return 0
