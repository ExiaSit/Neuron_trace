"""Use the frozen spatial P00115 route scorer and the fixed native APP2 connected-tree decoder."""

import argparse
import hashlib
import json
import sys
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch
from algorithms.tracing import foreign_soma

ROOT = Path(__file__).resolve().parents[1]
from pipeline.assets import models, CHECKS, verify
DECODER = ROOT / "pipeline/geometry"
LEARN = DECODER

def export(graph, model, weights, output, combined, grid, *, variant="0.84"):
    from tools.mask_neighbor_section import validate_features, POLICY
    validate_features(graph, model)
    sys.path[:0] = [str(LEARN), str(DECODER)]
    from train_rank import Rank
    import native
    from concurrent.futures import ProcessPoolExecutor

    global _ev, _cfg, _out
    torch.set_num_threads(3)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(output)
    output.mkdir(exist_ok=True, parents=True)
    swc = output / "swc"
    swc.mkdir()
    receipt = validate_release_weights(weights, variant)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    bank = [
        np.load(combined / "features.npy", mmap_mode="r"),
        np.load(model / "continuity/features.npz")["feats"],
        np.load(model / "lift_features.npy", mmap_mode="r"),
    ]
    ids = np.load(graph / "routes.npz")["ids"]
    assert all(b.shape[:2] == ids.shape for b in bank)
    dimension = sum(b.shape[-1] for b in bank)
    assert dimension == receipt["features"]
    nets = []
    hashes = {}
    for seed in receipt["seeds"]:
        w = weights / f"geometry_{seed}.pt"
        h = hashlib.sha256(w.read_bytes()).hexdigest()
        assert h == next(
            value
            for key, value in receipt["weights"].items()
            if Path(key).name == w.name
        )
        net = Rank(dimension).to(device)
        net.load_state_dict(torch.load(w, weights_only=True, map_location=device))
        nets.append(net.eval())
        hashes[w.name] = h
    prob = np.lib.format.open_memmap(
        output / "geometry_prob.npy", mode="w+", dtype="f2", shape=ids.shape
    )
    with torch.inference_mode():
        for i in range(0, len(ids), 1024):
            sl = slice(i, i + 1024)
            x = torch.as_tensor(
                np.concatenate([a[sl] for a in bank], axis=2),
                dtype=torch.float32,
                device=device,
            )
            mask = torch.as_tensor(ids[sl] >= 0, device=device)
            v = (sum(n(x, mask) for n in nets) / len(nets)).softmax(1).cpu().numpy()
            if not np.isfinite(v).all():
                raise ValueError("Invalid route scores")
            prob[sl] = v
    prob.flush()
    del prob
    _cfg = json.loads((DECODER / "selected.json").read_text())["geometry_balanced"]
    _ev = native.Evidence(graph, output, grid, ["geometry"])
    native.E = _ev
    _out = swc
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_export_tree, range(len(_ev.rows))))
    (output / "manifest.json").write_text(
        json.dumps(
            dict(
                variant=variant,
                foreign_soma_guard=foreign_soma.VERSION,
                input_policy=POLICY,
                graph_manifest_sha256=hashlib.sha256((graph / "inputs.json").read_bytes()).hexdigest(),
                weights=hashes,
                weights_dir=str(weights),
                graph=str(graph),
                decoder=_cfg,
                cells=rows,
            ),
            indent=1,
        )
    )


def _export_tree(i):
    try:
        block = _ev.native(i)
    except ValueError as error:
        if str(error) != "Expected ancestor-first native APP2 rows":
            raise
    else:
        return _select_and_write(i, block)

    # The frozen geometry decoder and its text writer both index by row.
    # Give both the same ordered view, keeping the registered input intact.
    import native
    from algorithms.tracing.soma_root_topology import tree_index

    row = _ev.rows[i]
    if _ev.families != {"geometry"}:
        raise ValueError("Reordering native input requires geometry-only scores")
    source = Path(row["input"]).read_bytes()
    if hashlib.sha256(source).hexdigest() != row["sha"]:
        raise ValueError(f"APP2 input differs from manifest: {row['input']}")
    lines = source.splitlines(keepends=True)
    slots = [n for n, line in enumerate(lines) if line.strip() and not line.lstrip().startswith(b"#")]
    data = [lines[n] for n in slots]
    sw = np.loadtxt(data, ndmin=2, usecols=range(7))
    root, children = tree_index(sw)
    order = [root]
    for node in order:
        order.extend(children[node])
    for slot, index in zip(slots, order):
        line = data[index]
        lines[slot] = line if line.endswith((b"\r", b"\n")) else line + b"\n"
    with TemporaryDirectory(prefix="084_native_") as tmp:
        path = Path(tmp) / "ordered.swc"
        path.write_bytes(b"".join(lines))
        digest = native.sha(path)
        # Each worker has its own Evidence instance. Restore the registration
        # even if the decoder rejects a different property of this tree.
        _ev.rows[i] = dict(row, input=str(path), sha=digest)
        try:
            result = _select_and_write(i, _ev.native(i))
        finally:
            _ev.rows[i] = row
    result.update(source=row["input"], source_sha256=row["sha"],
                  row_order=dict(method="ancestor-first-breadth-first", decoder_sha256=digest,
                                 original_root_line=slots[root] + 1))
    return result


def _select_and_write(i, block):
    import native

    row = _ev.rows[i]
    bodies = foreign_soma.candidates(row)
    eligible, cuts = foreign_soma.guard(block[0], row, bodies)
    selected = native.apply(block, _cfg)
    result = native.export_file(i, block, selected & eligible, _out)
    result.update(foreign_bodies=bodies, source_cuts=cuts, blocked_initial_nodes=int((selected & ~eligible).sum()))
    return result


def validate_release_weights(folder, variant="0.84"):
    if Path(folder).resolve() != (models()/"geometry").resolve():
        raise ValueError("Use V084_MODELS to configure the frozen model directory")
    verify("geometry/")
    return dict(features=36, seeds=[250115,250116],
                weights={Path(k).name:v for k,v in CHECKS.items() if k.startswith("geometry/")})

def validate_scored_section(section, variant="0.84"):
    manifest = json.loads((section / "final/manifest.json").read_text())
    from tools.mask_neighbor_section import POLICY
    if manifest.get("input_policy") != POLICY or manifest.get("graph_manifest_sha256") != hashlib.sha256((section / "graph/inputs.json").read_bytes()).hexdigest():
        raise ValueError("Scored section does not use the repaired-mask input policy")
    if manifest.get("foreign_soma_guard") != foreign_soma.VERSION:
        raise ValueError("Rebuild the initial trees with the current foreign soma guard in a fresh directory")
    if manifest.get("variant") != variant:
        raise ValueError(f"Expected a {variant} scored section")
    weights = Path(manifest["weights_dir"])
    official = validate_release_weights(weights, variant)
    if manifest["weights"] != official["weights"]:
        raise ValueError(f"Scored inputs do not match the released {variant} weights")


def main(args=None, *, variant="0.84"):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--graph", type=Path, required=True)
    p.add_argument("--model-features", type=Path, required=True)
    p.add_argument("--weights", type=Path, default=models()/"geometry")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args(args)
    validate_release_weights(a.weights, variant)
    g = a.graph.resolve()
    m = a.model_features.resolve()
    if (g / "geometry.json").is_file():
        grid = json.loads((g / "geometry.json").read_text())
        grid["step_um"] = grid.get("step_um", grid.get("grid_um", 2))
        combined = m / "graph_view"
    else:
        raise ValueError("Missing registered graph geometry")
    export(g, m, a.weights.resolve(), a.output.resolve(), combined, grid, variant=variant)
    return 0
