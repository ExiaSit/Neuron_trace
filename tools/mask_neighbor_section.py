"""Prepare a 0.84 competition graph exclusively from registered repaired-mask APP2 trees."""
import argparse
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
import sys

import numpy as np
import tifffile

from tools.strict_app2_section import METHODS, RECIPE, ROOT, read, save, sha

POLICY = "repaired-mask-app2-and-mask-neighborhood-v1"
GRAPH_FILES = ("inputs.json", "geometry.json", "graph.npz", "routes.npz", "source_visits.npz")
FEATURE_FILES = ("graph_view/features.npy", "continuity/features.npz", "lift_features.npy")


def link(dst, src):
    src = Path(src).resolve(strict=True)
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        dst.symlink_to(src)
    if dst.resolve(strict=True) != src:
        raise ValueError(f"Unexpected file at {dst}")


def prepare_cell(row, section, registry):
    cid = row["id"]
    manifest = row.get("pipeline_input_manifest")
    if not manifest:
        return None, {"id": cid, "reason": "no registered repaired mask"}
    spec = read(manifest)
    if spec["id"] != cid or Path(spec["raw"]).resolve() != Path(row["image"]).resolve():
        raise ValueError(f"Image registration mismatch for {cid}")
    source = Path(spec["config"]["output_root"])
    mask = source / "mask" / f"{cid}.tif"
    if not mask.is_file():
        return None, {"id": cid, "reason": "no registered repaired mask"}
    if "continuity" not in read(source / "status" / f"{cid}.json")["completed_stages"]:
        raise ValueError(f"Mask repair not completed for {cid}")
    cell = section / "trace" / cid
    cell.mkdir(exist_ok=True, parents=True)
    seed_file = source / "logs" / cid / "app2-seed.json"
    if seed_file.is_file():
        seed = read(seed_file)
    else:
        metadata = spec["metadata"]
        axes = (("soma_x", "xy_resolution"), ("soma_y", "xy_resolution"), ("soma_z", "z_resolution"))
        with tifffile.TiffFile(mask) as tif:
            seed = dict(shape_zyx=list(tif.series[0].shape),
                        image_xyz=[round(metadata[k] * metadata[res] / 1000) for k, res in axes])
    spacing = np.multiply(row["scale"], row["spacing_xyz"])
    if (list(row["shape_zyx"]) != seed["shape_zyx"] or
            np.linalg.norm((np.asarray(seed["image_xyz"]) - row["seed_local_xyz"]) * spacing) > 2):
        raise ValueError(f"Repaired foreground and registered soma coordinates disagree for {cid}")
    mask_hash = sha(mask)
    trace_path = Path("trace_app2/down_sampled_swcs_app2") / f"{cid}.swc"
    tree = source / trace_path
    working = source
    mode = "skeleton_soma"
    if not tree.is_file():
        working = cell / "mask_trace"
        link(working / "mask" / mask.name, mask)
        config = dict(spec["config"], output_root=str(working), output_mask_dir=str(working / "mask"),
                      output_mip_dir=str(working / "mips"), comparison_dir=str(working / "comparisons"),
                      app2_temp_dir=str(working / "scratch"), previous_swc_dirs=[], previous_app2_dirs=[])
        spec = dict(spec, config=config, old_swcs=[])
        tree = working / trace_path
        # A registered seed can still be traced on the repaired binary foreground
        # if the historical soma crop cannot be registered or contains no seed.
        mode_file = working / "mode.json"
        if mode_file.exists():
            mode = read(mode_file)["mode"]
        else:
            for mode in ("skeleton_soma", "mask"):
                config["app2_input_mode"] = mode
                save(working / "spec.json", spec)
                log = working / f"{mode}.log"
                with log.open("w") as stream:
                    proc = subprocess.run([sys.executable, str(ROOT / "08_trace_app2.py"), "--spec", str(working / "spec.json")], stdout=stream, stderr=subprocess.STDOUT)
                if proc.returncode == 0:
                    save(mode_file, {"mode": mode, "mask_sha256": mask_hash})
                    break
                details = log.read_text()
                if mode == "skeleton_soma" and any(reason in details for reason in ("Could not register soma crop", "not inside segmented soma", "outside the soma segmentation crop")):
                    continue
                if mode == "mask" and "outside mask foreground" in details:
                    return None, {"id": cid, "reason": "registered seed outside repaired foreground", "log": str(log)}
                raise RuntimeError(f"Mask APP2 failed for {cid}: {log}")
            else:
                raise RuntimeError(f"No mask APP2 produced for {cid}")
        if read(mode_file)["mask_sha256"] != mask_hash:
            raise ValueError(f"Stale mask APP2 for {cid}")
    skeleton = None
    if mode == "skeleton_soma":
        audit = read(working / "logs" / cid / "app2-input.json")
        if audit["method"] not in METHODS or audit["source_mask_sha256"] != mask_hash or Path(audit["source_mask"]).resolve() != mask.resolve():
            raise ValueError(f"APP2 receipt does not match repaired foreground for {cid}")
        skeleton = str(working / "app2_input" / f"{cid}_skeleton.tif")
    trace = cell / "app2.swc"
    link(trace, tree)
    rec = {k:row[k] for k in ("id","document","offset","scale","spacing_xyz","seed_local_xyz","seed_um","image","shape_zyx","registration_status")}
    rec.update(input=str(trace), pipeline_input_manifest=manifest, skeleton_mask=skeleton,
               source="repaired_mask_app2", mask=str(mask), app2_mode=mode)
    save(cell / "provenance.json", {"policy": POLICY, "mask_sha256": mask_hash, "swc_sha256": sha(trace), "trace": str(tree), "mode": mode})
    return rec, None


def fingerprint(folder, files):
    return {f: sha(folder / f) for f in files}


def validate_features(graph, model):
    receipt = read(model / "mask_input_policy.json")
    if receipt.get("policy") != POLICY or receipt["graph"] != fingerprint(graph, GRAPH_FILES) or receipt["features"] != fingerprint(model, FEATURE_FILES):
        raise ValueError("Features were not produced from this repaired-mask graph")
    for row in read(graph / "inputs.json"):
        if row.get("source") != "repaired_mask_app2" or sha(row["input"]) != row["sha"]:
            raise ValueError(f"Unverified APP2 source for {row['id']}")


def checked_graph_rows(dest, valid):
    """Keep the graph's original spelling for paths crossing the registered section symlink."""
    manifest = dest / "input/cells.json"
    original = read(manifest)
    if valid == original:
        return valid
    summary = read(dest / "graph/graph_summary.json")
    if sha(manifest) != summary["manifest_sha256"] or len(original) != len(valid):
        raise ValueError("The mask-trace registry changed; use a fresh output directory")
    traces = {r["id"]: r for r in read(dest / "graph/inputs.json")}
    for old, new in zip(original, valid):
        candidate = dict(new)
        for key in ("input", "skeleton_mask"):
            if old.get(key) and new.get(key) and old[key] != new[key]:
                if Path(old[key]).resolve(strict=True) == Path(new[key]).resolve(strict=True):
                    candidate[key] = old[key]
        if candidate != old or sha(new["input"]) != traces[new["id"]]["sha"]:
            raise ValueError("The mask-trace registry changed; use a fresh output directory")
    return original


def features(registry, dest, workers):
    rows = read(registry / "input/cells.json")
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate registered cell")
    with ThreadPoolExecutor(workers) as pool:
        parts = list(pool.map(lambda r: prepare_cell(r, dest, registry), rows))
    valid = sorted((r for r, _ in parts if r), key=lambda r: r["id"])
    if not valid:
        raise ValueError("No registered repaired-mask traces")
    if (dest / "graph/graph_summary.json").exists():
        valid = checked_graph_rows(dest, valid)
    save(dest / "trace_status.json", dict(expected=len(rows), eligible=len(valid), excluded=[err for _, err in parts if err]))
    save(dest / "input/cells.json", valid)
    link(dest / "input/section.json", registry / "input/section.json")
    graph, model = dest / "graph", dest / "model"
    if (model / "mask_input_policy.json").exists():
        validate_features(graph, model)
        if read(graph / "graph_summary.json")["manifest_sha256"] != sha(dest / "input/cells.json"):
            raise ValueError("Cell registry changed; use a fresh output")
        return
    subprocess.run([sys.executable, str(RECIPE / "build.py"), "--input", str(dest / "input"), "--output", str(graph)], check=True)
    model.mkdir(exist_ok=True)
    if not (registry/"model/image_2um.json").exists():
        from pipeline.field import byte_field
        (registry/"model").mkdir(exist_ok=True)
        for filename in ("geometry.json","graph.npz"):
            link(registry/"graph"/filename,graph/filename)
        byte_field(registry)
    link(model / "image_2um.npy", registry / "model/image_2um.npy")
    link(model / "image_2um.json", registry / "model/image_2um.json")
    sys.path.insert(0, str(RECIPE))
    import run_models
    combined, _ = run_models.setup_context(model, graph)
    run_models.feature_generation(model, combined)
    save(model / "mask_input_policy.json", dict(policy=POLICY, graph=fingerprint(graph, GRAPH_FILES), features=fingerprint(model, FEATURE_FILES)))


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registered-section", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", default=4, type=int)
    a = parser.parse_args(args)
    features(a.registered_section.resolve(), a.output.resolve(), a.workers)
    return 0


def validate_neighbor(folder, cid, row):
    cell = folder / "cells" / cid
    spec = read(cell / "spec.json")
    merge = read(cell / "merge_audit.json")
    cfg = spec["config"]
    mask = cell / "mask" / (cid + ".tif")
    tree = cell / "trace_app2/down_sampled_swcs_app2" / (cid + ".swc")
    if (spec["id"] != cid or not mask.is_file() or Path(spec["raw"]).resolve() != Path(row["image"]).resolve()
            or Path(spec["mask"]).resolve() != mask.resolve() or cfg["app2_input_mode"] != "mask"
            or spec.get("old_swcs") or not merge["seed_foreground"] or merge["union"] < merge["original"]
            or sha(tree) != sha(folder / "swc" / (cid + ".swc"))):
        raise ValueError(f"Neighborhood donor is not a registered union-mask APP2: {cid}")


def run_section(args, *, variant="0.84"):
    from tools.ownership_rank_inference import validate_scored_section
    parser = argparse.ArgumentParser(description=f"Run the frozen two-source {variant} from a registered section to final SWCs")
    parser.add_argument("--registered-section", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4)
    opts = parser.parse_args(args)
    src, dest = opts.registered_section.resolve(), opts.output.resolve()
    from pipeline.assets import verify
    verify("geometry/")
    verify("terminal/")
    features(src, dest, opts.workers)
    def stage(*args):
        subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), variant, *map(str, args)], check=True)
    if not (dest / "final/manifest.json").exists():
        stage("--graph", dest / "graph", "--model-features", dest / "model", "--output", dest / "final")
    validate_scored_section(dest, variant)
    for name in ("optical", "neighbor"):
        link(dest / name, src / name)
    link(dest / "model/swc", dest / "final/swc")
    production = dest / "production"
    ext = production / "extension"
    if not (ext / "manifest.json").exists():
        stage("extend", "--section", dest, "--evidence", dest, "--output", ext, "--workers", opts.workers)
    bundle = production / "bundle.json"
    descriptors = dict(variant=variant, section=str(dest), extension=str(ext), scored_section=str(dest))
    if bundle.exists():
        if read(bundle) != descriptors:
            raise ValueError("Existing bundle points to another input")
    else:
        save(bundle, descriptors)
    stage("finish", "--bundle", bundle, "--output", production / "output", "--workers", opts.workers)
    from pipeline.section import publish
    publish(dest)
    return 0
