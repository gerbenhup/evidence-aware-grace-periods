"""Participants and their records.

The database (`paths.data_file`, layout in data/README.md) holds one group per participant with
one subgroup per record; a record starts event-free and ends at an occlusion, or contains none.
Participants get anonymised ids (`create_participants`; the map to the database keys is
`<output_dir>/id_map.json`). Record ids are the database record names.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

from . import cache
from .config import Config

FS = 32.0             # sampling rate of PPG and accelerometry
ACC_PER_G = 512.0     # accelerometry is stored in counts
PPG_CHANNEL = 3       # database channels: ppg gain, led power, ambient, ppg, acc x, y, z
ACC_CHANNELS = slice(4, 7)


def create_participants(config: Config) -> None:
    """Participant table (anonymised ids 001, 002, ... in the sorted order of the database keys) and
    the private map back to the keys."""
    with h5py.File(config.paths.resolve('data_file'), 'r') as hf:
        keys = sorted(k for k in hf.keys() if len(hf[k]) > 0)
        # analysed occlusions per participant, for the stratified cross-validation (cv.py)
        n_occ = [sum(bool((hf[k][r]['ANN'][:] == 1).any()) for r in hf[k]) for k in keys]
    ids = [f'{i + 1:03d}' for i in range(len(keys))]
    path = config.paths.resolve('participants_file')
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({'participant_id': ids, 'n_occlusions': n_occ}).to_csv(path, index=False)
    id_map_path(config).parent.mkdir(parents=True, exist_ok=True)
    id_map_path(config).write_text(json.dumps(dict(zip(ids, keys)), indent=1), encoding='utf-8')
    print(f'{len(ids)} participants written to {path}')


def record_id_of(meta: dict) -> str:
    """Record id from an artifact's metadata (key 'record_id'; the stored artifacts use 'side')."""
    return meta['record_id'] if 'record_id' in meta else meta['side']


def load_participants(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={'participant_id': str}, keep_default_na=False)
    if 'participant_id' not in df.columns:
        raise ValueError(f'{path} lacks the column participant_id')
    if df['participant_id'].duplicated().any():
        raise ValueError(f'{path} has duplicate participant IDs')
    return df.sort_values('participant_id').reset_index(drop=True)


@dataclass
class RecordData:
    participant_id: str
    record_id: str
    ppg: np.ndarray            # [N, 1] float32, raw
    acc: np.ndarray            # [N, 3] float32, in g
    annotations: np.ndarray    # [N] bool, True during an occlusion
    fs: float
    L: int
    contains_ohca: bool

    def fetch(self) -> Tuple[np.ndarray, np.ndarray]:
        return np.concatenate([self.ppg, self.acc], axis=1), self.annotations

    # ---- persistence --------------------------------------------------------

    def save(self, path: Path, stage_hash: str) -> None:
        meta = {k: getattr(self, k) for k in ('participant_id', 'record_id', 'fs', 'L', 'contains_ohca')}
        cache.save_npz(path, {'ppg': self.ppg, 'acc': self.acc, 'annotations': self.annotations, 'meta': np.array(json.dumps(meta))}, stage_hash)

    @staticmethod
    def load(path: Path, stage_hash: Optional[str] = None) -> 'RecordData':
        arrays = cache.load_npz(path, stage_hash)
        meta = json.loads(str(arrays['meta']))
        return RecordData(ppg=arrays['ppg'], acc=arrays['acc'], annotations=arrays['annotations'],
                          participant_id=meta['participant_id'], record_id=record_id_of(meta),
                          fs=meta['fs'], L=meta['L'], contains_ohca=meta['contains_ohca'])

    # ---- creation -----------------------------------------------------------

    @staticmethod
    def create(config: Config, participant_id: str, db_key: str, record_id: str) -> 'RecordData':
        """One database segment: raw PPG and accelerometry (counts -> g) at 32 Hz; annotations
        are the occlusion samples (ANN == 1). The start is cropped to a multiple of L, which
        keeps the occlusion at the end."""
        L = config.data.L
        with h5py.File(config.paths.resolve('data_file'), 'r') as hf:
            group = hf[db_key][record_id]
            x = group['X'][:]
            ann = group['ANN'][:]
        new_start = len(x) % L
        annotations = np.asarray(ann[new_start:] == 1, dtype=bool)
        return RecordData(
            participant_id=participant_id, record_id=record_id,
            ppg=np.ascontiguousarray(x[new_start:, PPG_CHANNEL:PPG_CHANNEL + 1], dtype=np.float32),
            acc=np.ascontiguousarray(x[new_start:, ACC_CHANNELS] / ACC_PER_G, dtype=np.float32),
            annotations=annotations, fs=FS, L=L, contains_ohca=bool(annotations.any()),
        )


def record_path(config: Config, participant_id: str, record_id: str) -> Path:
    return config.paths.resolve('output_dir') / 'records' / f'{participant_id}-{record_id}.npz'


def _index_path(config: Config) -> Path:
    return config.paths.resolve('output_dir') / 'records' / 'index.json'


def id_map_path(config: Config) -> Path:
    return config.paths.resolve('output_dir') / 'id_map.json'


@lru_cache(maxsize=None)
def _index(path: str) -> Dict[str, Tuple[str, ...]]:
    return {pid: tuple(records) for pid, records in json.loads(Path(path).read_text(encoding='utf-8')).items()}


def record_ids(config: Config, participant_id: str) -> Tuple[str, ...]:
    """The records (database segments) of a participant, as listed by the records stage."""
    path = _index_path(config)
    if not path.exists():
        raise FileNotFoundError(f'{path} missing: run the records stage first')
    return _index(str(path))[participant_id]


def _write_index(config: Config, participants: pd.DataFrame) -> Dict[str, str]:
    id_map = json.loads(id_map_path(config).read_text(encoding='utf-8'))
    with h5py.File(config.paths.resolve('data_file'), 'r') as hf:
        index = {pid: sorted(hf[id_map[pid]]) for pid in participants['participant_id']}
    path = _index_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(index), encoding='utf-8')
    _index.cache_clear()
    return id_map


def create_records(config: Config, participants: pd.DataFrame, progress: bool = True, workers: int = 16) -> None:
    from joblib import Parallel, delayed
    from tqdm import tqdm
    stage_hash = config.stage_hash('records')
    id_map = _write_index(config, participants)
    todo = [(pid, rid) for pid in participants['participant_id'] for rid in record_ids(config, pid)
            if not cache.is_valid(record_path(config, pid, rid), stage_hash)]

    def make(pid: str, rid: str) -> None:
        RecordData.create(config, pid, id_map[pid], rid).save(record_path(config, pid, rid), stage_hash)

    Parallel(n_jobs=workers)(delayed(make)(pid, rid) for pid, rid in tqdm(todo, desc='Records', disable=not progress))


def load_records(config: Config, participant_ids: List[str]) -> List[RecordData]:
    stage_hash = config.stage_hash('records')
    return [RecordData.load(record_path(config, pid, rid), stage_hash) for pid in participant_ids for rid in record_ids(config, pid)]
