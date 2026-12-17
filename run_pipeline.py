#!/usr/bin/env python3
"""Canonical v0.84 CLI. The 0.84c spelling is a compatibility alias."""
from pathlib import Path
import sys, argparse, fcntl, hashlib
from pipeline.assets import ROOT, verify, digest


def release_digest():
    h = hashlib.sha256()
    for pattern in (
        "*.py",
        "algorithms/**/*.py",
        "pipeline/**/*.py",
        "tools/*.py",
        "utils/*.py",
        "vendor/pylib/**/*.py",
        "pipeline/geometry/selected.json",
        "tools/vaa3d-cnn3",
        "tools/app2_cnn3.gdb",
    ):
        for file in sorted(ROOT.glob(pattern)):
            h.update(str(file.relative_to(ROOT)).encode())
            h.update(file.read_bytes())
    return h.hexdigest()


def main(argv=None):
    if not __debug__:
        raise RuntimeError("Do not disable validation with python -O")
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] in (["0.84"], ["0.84c"], ["v0.84"]):
        args = args[1:]
    if args[:1] == ["train"]:
        from pipeline.training import main as train

        return train(args[1:])
    if args[:1] == ["section"]:
        from pipeline.section import run_section

        return run_section(args[1:])
    if args[:1] == ["prepare"]:
        from tools.mask_neighbor_section import main as prepare

        return prepare(args[1:])
    if args[:1] == ["extend"]:
        from tools.run_neighbor_extension import main as extend

        return extend(args[1:])
    if args[:1] == ["finish"]:
        from tools.finish_ownership_variant import main as finish

        return finish("0.84", args[1:])
    if "--graph" in args:
        from tools.ownership_rank_inference import main as rank

        return rank(args)
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Other commands: section, prepare, extend, finish, train. See README.md.",
    )
    parser.add_argument("command", choices=["check", "reconstruct"])
    parser.add_argument("--config", required=True)
    opt = parser.parse_args(args)
    from pipeline.inputs import configure, prepare

    cfg, rows = configure(opt.config)
    from pipeline.section import register, describe, evidence, run_section

    info = describe(cfg, rows)
    print(
        "Verified",
        len(rows),
        "crops, native shape",
        info["shape_xyz"],
        "and model checksums",
        flush=True,
    )
    if opt.command == "check":
        return 0
    folder = Path(cfg["output"])
    folder.mkdir(exist_ok=True, parents=True)
    with open(folder / "reconstruct.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from tools.strict_app2_section import save, read
        from utils.preparation import source_path, stamp

        inputs = [cfg[k] for k in ["metadata", "image_8bit", "optical_16bit"]]
        inputs.extend(
            source_path({"v3d_root": cfg["crops"]}, r["cell_id"], r) for r in rows
        )
        signature = dict(
            code=release_digest(),
            config=cfg,
            inputs=[stamp(Path(p)) for p in inputs],
            metadata_sha256=digest(cfg["metadata"]),
            models=digest(ROOT / "models.sha256.json"),
            version="0.84",
        )
        binding = folder / "inputs.json"
        if binding.exists() and read(binding) != signature:
            raise ValueError("Changed inputs/config. Choose a fresh output directory.")
        save(binding, signature)
        reg = folder / "registered"
        specs = prepare(cfg, rows)
        if not (reg / "input/cells.json").exists():
            register(cfg, rows, specs, reg)
        evidence(reg, cfg["workers"])
        return run_section(
            [
                "--registered-section",
                str(reg),
                "--output",
                str(folder / "reconstruction"),
                "--workers",
                str(cfg["workers"]),
            ]
        )


if __name__ == "__main__":
    sys.exit(main())
