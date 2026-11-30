from __future__ import annotations
import hashlib
import json
from pathlib import Path
from dataclasses import asdict

def file_digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()

def input_provenance(cfg):
    return {"input_sha256": file_digest(cfg.paths.input_data),
            "preprocess": asdict(cfg.preprocess)}

def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def verify_digest(path, expected):
    if not expected or file_digest(path) != expected:
        raise ValueError(f"Missing or mismatched provenance: {path}. Regenerate in a fresh output directory.")

def require_new_run(path):
    if (Path(path) / "hmm_results.npz").exists() or (Path(path) / "hmm_meta.json").exists():
        raise FileExistsError(f"Run already exists: {path}. Use a fresh output root.")
