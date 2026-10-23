"""Artifact store with configuration stamps.

Each artifact `<name>` is accompanied by `<name>.meta.json` holding the stage hash of the
configuration that produced it. Loading an artifact whose stamp differs from the current
configuration raises `StaleArtifactError` instead of silently reusing it.
"""
from __future__ import annotations

import json
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np


class StaleArtifactError(RuntimeError):
    pass


def _meta_path(path: Path) -> Path:
    return path.with_name(path.name + '.meta.json')


def read_meta(path: Path) -> Dict[str, Any]:
    with open(_meta_path(path), 'r', encoding='utf-8') as f:
        return json.load(f)


def is_valid(path: Path, stage_hash: str) -> bool:
    if not path.exists() or not _meta_path(path).exists():
        return False
    stamp = read_meta(path).get('stage_hash')
    if stamp != stage_hash:
        raise StaleArtifactError(
            f'{path} was produced with stage hash {stamp}, current configuration is {stage_hash}. '
            f'Move or delete the stale artifacts (or restore the configuration) before rerunning.'
        )
    return True


def write_meta(path: Path, stage_hash: str, extra: Optional[Dict[str, Any]] = None) -> None:
    meta = {'stage_hash': stage_hash, 'created': time.strftime('%Y-%m-%d %H:%M:%S'), **(extra or {})}
    tmp = _meta_path(path).with_suffix('.tmp')
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2, default=str)
    os.replace(tmp, _meta_path(path))


def save_pickle(path: Path, obj: Any, stage_hash: str, extra: Optional[dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, path)
    write_meta(path, stage_hash, extra)


def load_pickle(path: Path, stage_hash: Optional[str] = None) -> Any:
    if stage_hash is not None and not is_valid(path, stage_hash):
        raise FileNotFoundError(path)
    with open(path, 'rb') as f:
        return pickle.load(f)


def save_npz(path: Path, arrays: Dict[str, np.ndarray], stage_hash: str, extra: Optional[dict] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + '.tmp.npz')
    np.savez(tmp, **arrays)
    os.replace(tmp, path)
    write_meta(path, stage_hash, extra)


def load_npz(path: Path, stage_hash: Optional[str] = None) -> Dict[str, np.ndarray]:
    if stage_hash is not None and not is_valid(path, stage_hash):
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        return {k: data[k] for k in data.files}
