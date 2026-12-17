"""Local model registry. Refuse modified weights before deserializing them."""

import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKS = json.loads((ROOT / "models.sha256.json").read_text())
SOMA = "Dataset206_SomaSeg_rotate_labeled_no_bkg"
NEURITE = "Dataset169_hb_10k"
OPTICAL = "Dataset180_author_newcel01_verified/model"


def models():
    return Path(os.environ.get("V084_MODELS", ROOT / "models")).resolve()


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify(prefix=""):
    for file, expected in CHECKS.items():
        if file.startswith(prefix) and digest(models() / file) != expected:
            raise ValueError(f"Unexpected model SHA-256: {file}")
