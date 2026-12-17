"""One isolated section, native coordinates. No dependencies on previous reconstructions."""

import csv, json, hashlib, os, shutil, sys, subprocess, struct, math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pipeline.assets import SOMA, NEURITE, ROOT, verify, digest
from utils import preparation as prep
from utils.case_worker import save_json


def check_crop(crop, row):
    with crop.open("rb") as f:
        header = f.read(43)
    magic = {
        ".v3dpbd": b"v3d_volume_pkbitdf_encod",
        ".v3draw": b"raw_image_stack_by_hpeng",
    }
    if (
        len(header) != 43
        or magic.get(crop.suffix) != header[:24]
        or header[24:27] != b"L\x01\x00"
    ):
        raise ValueError(f"Expected little-endian uint8 V3DPBD or V3DRAW: {crop}")
    x, y, z, n = struct.unpack("<4I", header[27:])
    if (
        min(x, y, z, n) <= 0
        or crop.stat().st_size <= 43
        or (crop.suffix == ".v3draw" and crop.stat().st_size != 43 + x * y * z * n)
    ):
        raise ValueError(f"Invalid crop size: {crop}")
    for a, dim in zip("xyz", (x, y, z)):
        if not (
            0 <= float(row["soma_" + a]) < dim
            and math.isfinite(float(row["original_" + a]))
        ):
            raise ValueError(f'Invalid {a} coordinate in row {row["cell_id"]}')


def configure(path):
    path = Path(path).resolve()
    cfg = json.loads(path.read_text())
    for k in ("crops", "metadata", "image_8bit", "optical_16bit", "models", "output"):
        cfg[k] = str((path.parent / Path(cfg[k]).expanduser()).resolve())
    for k in ("app2_target", "app2_neighbor", "nnunet"):
        value = cfg[k]
        exe = shutil.which(str(path.parent / value) if "/" in value else value)
        if not exe:
            raise FileNotFoundError(value)
        cfg[k] = exe
    os.environ.update(
        V084_MODELS=cfg["models"],
        CUDA_VISIBLE_DEVICES=str(cfg["gpu_id"]),
        V084_NEIGHBOR=cfg["app2_neighbor"],
    )
    if (
        not isinstance(cfg["workers"], int)
        or cfg["workers"] < 1
        or cfg["device"] not in ("cpu", "cuda")
    ):
        raise ValueError("workers/device")
    if cfg["device"] == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if not all(
        Path(cfg[k]).is_file() for k in ["image_8bit", "optical_16bit", "metadata"]
    ):
        raise ValueError("Missing native image, optical volume or metadata")
    for cmd in ("xvfb-run", "xauth", "Xvfb"):
        if not shutil.which(cmd):
            raise FileNotFoundError(cmd)
    if Path(cfg["app2_target"]).resolve() == ROOT / "tools/vaa3d-cnn3":
        subprocess.run([cfg["app2_target"], "--check"], check=True)
    with open(cfg["metadata"], encoding="utf-8-sig", newline="") as f:
        rows = [
            r for r in csv.DictReader(f) if r["document_name"] == cfg["document_name"]
        ]
    if not rows or len(set(int(r["cell_id"]) for r in rows)) != len(rows):
        raise ValueError("Empty section or duplicate IDs")
    for row in rows:
        if not row["cell_id"].isdigit():
            raise ValueError("Expected numeric cell IDs")
        source = Path(row["v3dpbd_file"].replace(chr(92), "/"))
        if source.is_absolute() or ".." in source.parts:
            raise ValueError("Crop path must be relative")
        crop = prep.source_path({"v3d_root": cfg["crops"]}, row["cell_id"], row)
        check_crop(crop, row)
    verify()
    return cfg, rows


def prepare(cfg, rows):
    base = Path(cfg["output"])
    root = base / "inputs"

    def network(name):
        return dict(
            dataset_name=name,
            dataset_id=int(name[7:10]),
            results=cfg["models"],
            trainer="nnUNetTrainer",
            fold=0,
            checkpoint="checkpoint_final.pth",
        )

    params = dict(
        method_version="v0.84",
        output_root=str(root),
        prepared_root=str(base / "prepared"),
        v3d_root=cfg["crops"],
        direct_inputs=True,
        python_executable=sys.executable,
        app2_temp_dir=str(root / "scratch"),
        output_mask_dir=str(root / "mask"),
        output_mip_dir=str(root / "mips"),
        comparison_dir=str(root / "comparisons"),
        vaa3d_app2=cfg["app2_target"],
        vaa3d_resample="",
        app2_input_mode="skeleton_soma",
        app2_expected_cnn_type=3,
        app2_soma_source="segmentation",
        app2_soma_shape="signal_surface",
        app2_soma_opening_radius_um=3,
        mask_compute_backend="cpu",
        mask_growth_direction="per_soma_top",
        mask_mip=dict(
            mode="multiscale", thicknesses=[8, 16, 32], overlap=0.5, min_axes=2
        ),
        local_pair_mip=dict(
            enabled=True,
            max_gap=70,
            segment_length=12,
            margin=6,
            corridor_radius=3,
            min_signal_fraction=0.85,
            max_dark_run=2,
        ),
        models=dict(soma=network(SOMA), neurite=network(NEURITE)),
        soma_crop_shape=[128] * 3,
        nnunet_executable=cfg["nnunet"],
        gpu_id=cfg["gpu_id"],
        inference_device=cfg["device"],
        inference_batch_size=cfg.get("inference_batch_size", 8),
        skip_existing=True,
    )
    specs = []
    for r in rows:
        s = prep.case(params, r["cell_id"], r)
        s["metadata"] = {
            k: float(r[k])
            for k in ("soma_x", "soma_y", "soma_z", "xy_resolution", "z_resolution")
        }
        s["old_swcs"] = []
        specs.append(s)

    def step(job):
        s, error = prep.run_one(job)
        if error:
            raise RuntimeError((s["id"], error))

    def repair(s):
        cid = s["id"]
        spec = root / "manifests" / f"{cid}.json"
        key = (
            [s]
            + [
                prep.stamp(Path(s[k]))
                for k in ("raw", "mask", "soma_mask", "soma_json")
            ]
            + [digest(ROOT / "07_reconnect_mask.py")]
        )
        s["fingerprint"] = hashlib.sha256(
            json.dumps(key, sort_keys=True).encode()
        ).hexdigest()
        save_json(spec, s)
        log = root / "manifests" / f"{cid}.log"
        with log.open("w") as out:
            if subprocess.call(
                [
                    sys.executable,
                    str(ROOT / "07_reconnect_mask.py"),
                    "--spec",
                    str(spec),
                ],
                stdout=out,
                stderr=subprocess.STDOUT,
            ):
                raise RuntimeError(f"Mask repair failed. See {log}")
        print("Repaired", cid, flush=True)

    with ThreadPoolExecutor(min(4, cfg["workers"])) as pool:
        for n in (1, 2, 3):
            list(pool.map(step, [(s, n) for s in specs]))
        for kind in ["soma", "neurite"]:
            prep.inference(specs, kind)
        list(pool.map(step, [(s, 6) for s in specs]))
    with ThreadPoolExecutor(cfg["workers"]) as pool:
        list(pool.map(repair, specs))
    return specs
