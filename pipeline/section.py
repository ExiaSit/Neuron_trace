"""Build an independent section registry and publish a filtered physical export."""

import csv
import shutil
import struct
import subprocess
import sys
from pathlib import Path
import numpy as np
import tifffile
from pipeline.assets import ROOT, digest
from pipeline.roi_from_raw import header
from pipeline.native_registration import verify as recheck
from tools.section_registration import adaptive_align
from tools.strict_app2_section import read, save
from tools.mask_neighbor_section import run_section


def describe(cfg, rows):
    depth, x, y, z, n, order = header(cfg["image_8bit"])
    if (depth, order) != (1, "<"):
        raise ValueError("Expected little-endian 8-bit V3DRAW")
    spacing = {
        (float(r["xy_resolution"]) / 1000, float(r["z_resolution"]) / 1000)
        for r in rows
    }
    xy, dz = next(iter(spacing))
    if len(spacing) != 1 or not (np.isfinite([xy, dz]).all() and min(xy, dz) > 0):
        raise ValueError("Inconsistent or invalid section calibration")
    u16 = cfg["optical_16bit"]
    raw = u16.lower().endswith(".v3draw")
    if raw:
        if header(u16)[:4] != (2, x, y, z):
            raise ValueError("Optical geometry mismatch")
    else:
        from pipeline.optical.pool import layout

        layout(u16, 0, [x, y, z])
    for row in rows:
        if not all(
            0 <= float(row["original_" + a]) < limit
            for a, limit in zip("xyz", (x, y, z))
        ):
            raise ValueError(
                f"Original soma outside native volume for {row['cell_id']}"
            )
    return dict(
        document=cfg["document_name"],
        shape_xyz=[x, y, z],
        channels=n,
        spacing_xyz=[xy, xy, dz],
        v3draw=cfg["image_8bit"],
        raw16=u16 if raw else None,
        h5=None if raw else u16,
    )


def register(cfg, metadata, specs, reg):
    info = describe(cfg, metadata)
    reg = Path(reg)
    cells = []
    sources = {}
    for row, s in zip(metadata, specs):
        cid = row["cell_id"]
        if s["id"] != cid:
            raise ValueError("Row order changed")
        with open(s["source"], "rb") as src:
            buf = src.read(43)
        if buf[24:25] != b"L":
            raise ValueError("Expected little-endian crop")
        kind, x, y, z, n = struct.unpack("<H4I", buf[25:])
        with tifffile.TiffFile(s["raw"]) as tif:
            shape = list(tif.series[0].shape)
        seed = [
            round(float(row["soma_" + axis]) * float(row[res]) / 1000)
            for axis, res in zip(
                "xyz", ("xy_resolution", "xy_resolution", "z_resolution")
            )
        ]
        if (
            kind != 1
            or len(shape) != 3
            or any(not 0 <= a < b for a, b in zip(seed, shape[::-1]))
        ):
            raise ValueError("Invalid crop or seed for " + cid)
        offset = np.floor(
            [
                float(row["original_" + a]) - float(row["soma_" + a]) + 1e-6
                for a in "xyz"
            ]
        ).astype(int)
        mf = Path(s["config"]["output_root"]) / "manifests" / (cid + ".json")
        cells.append(
            dict(
                id=cid,
                document=info["document"],
                image=s["raw"],
                mask=s["mask"],
                pipeline_input_manifest=str(mf),
                spacing_xyz=info["spacing_xyz"],
                shape_zyx=shape,
                seed_local_xyz=seed,
                scale=(np.array([x, y, z]) / shape[::-1]).tolist(),
                nominal_offset=offset.tolist(),
            )
        )
        sources[cid] = s
    trials = []
    for channel in range(info["channels"]):
        checks = []
        for i in range(0, len(cells), 32):
            checks.extend(
                adaptive_align(
                    info["document"], cells[i : i + 32], info, channel, "cpu"
                )
            )
        trials.append(
            (
                sum(x["registration_status"] == "verified" for x in checks),
                channel,
                checks,
            )
        )
        if trials[-1][0] == len(cells):
            break
    _, ch, checks = max(trials, key=lambda v: (v[0], -v[1]))
    info["channel"] = ch
    accepted = []
    excluded = []
    byid = {r["id"]: r for r in cells}
    for a in checks:
        r = byid[a["id"]]
        off = a["fitted_offset"]
        if a["registration_status"] != "verified":
            other = (
                recheck(info, r, sources[r["id"]], off)
                if sources[r["id"]]["source"].lower().endswith(".v3dpbd")
                else None
            )
            a["native_recheck"] = other
            if not other or other.get("status") != "verified":
                excluded.append(
                    dict(id=r["id"], reason="Native registration unverified")
                )
                continue
            off = other["offset"]
        r.update(offset=off, registration_status="image_ncc_verified")
        r["seed_um"] = (
            ((np.array(r["seed_local_xyz"]) + 0.5) * r["scale"] + off - 0.5)
            * r["spacing_xyz"]
        ).tolist()
        accepted.append(r)
    if len(checks) != len(cells) or not accepted:
        raise ValueError("No valid registration or missing checks")
    save(reg / "input/section.json", info)
    save(
        reg / "input/registration.json",
        dict(channel=ch, channel_fit_counts=[v[0] for v in trials], checks=checks),
    )
    save(reg / "input/excluded.json", excluded)
    save(reg / "input/cells.json", sorted(accepted, key=lambda r: r["id"]))


def evidence(reg, workers):
    op = reg / "optical"

    def run(module, *args):
        subprocess.run(
            [sys.executable, "-m", "pipeline." + module, *map(str, args)],
            check=True,
            cwd=ROOT,
        )

    run("optical.pool", reg, "--workers", min(4, workers))
    for phase, marker in [
        ("medium", "medium.npz"),
        ("foreground", "foreground.json"),
        ("medial", "medial.npz"),
    ]:
        if not (op / marker).exists():
            run("optical.measure", phase, op)
    if not (reg / "neighbor/availability.json").is_file():
        run("neighbor", reg, "--workers", workers)


def publish(dest):
    final = dest / "production/output/final"
    rows = {x["id"]: x for x in read(dest / "input/cells.json")}
    records = read(final / "audit.json")["cells"]
    if len(records) != len(rows) or set(rows) != {a["id"] for a in records}:
        raise ValueError("Incomplete final registry")
    folder = dest / "publish_20um_swc"
    folder.mkdir(exist_ok=True)
    items = []
    for rec in records:
        k = rec["id"]
        r = rows[k]
        name = k + ".swc"
        swc = final / "swc" / name
        if rec["sha256"] != digest(swc) or rec["selected"] != (rec["length_um"] > 20):
            raise ValueError("Invalid resampled SWC " + k)
        if rec["selected"]:
            shutil.copyfile(swc, folder / name)
        item = dict(
            cell_id=k,
            document_name=r["document"],
            version="0.84",
            nodes=rec["nodes"],
            length_um=rec["length_um"],
            selected=rec["selected"],
            sha256=rec["sha256"],
            swc_path=str(swc.relative_to(dest)),
            publish_path=("publish_20um_swc/" + name) if rec["selected"] else "",
        )
        for prefix, arr in [
            ("soma_native", np.divide(r["seed_um"], r["spacing_xyz"])),
            ("offset", r["offset"]),
            ("scale", r["scale"]),
            ("um_per_swc", rec["um_per_swc_xyz"]),
            ("native_pitch", r["spacing_xyz"]),
        ]:
            for axis, v in zip("xyz", arr):
                item[
                    prefix + "_" + axis + ("_um" if prefix == "native_pitch" else "")
                ] = v
        items.append(item)
    selected = {r["cell_id"] + ".swc" for r in items if r["selected"]}
    if {f.name for f in folder.glob("*.swc")} != selected:
        raise ValueError("Stale published SWCs")
    for name, batch in [
        ("metadata.csv", items),
        ("metadata_1um.csv", [i for i in items if i["selected"]]),
    ]:
        with (dest / name).open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(items[0]))
            writer.writeheader()
            writer.writerows(batch)
    print("Reconstructed", len(items), "selected >20 um", len(selected), flush=True)
