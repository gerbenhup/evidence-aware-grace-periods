"""Dataset description: counts of the analysis population and the sizes of the cross-validation sets
(python -m ohca describe). Aggregates only.

Manuscript: Results, "Dataset" (text and Table "split sizes"). The participant flowchart counts come from the
`segment` stage (<results_dir>/population_counts.json).

Per record, from the record files (output_dir/records):
  N_pos   1 if the record ends in an analysed occlusion
  T_mon   monitored event-free time, the denominator of the false-alarm rates (kernels._finalize): the time from the
          record start to the occlusion onset for a record with an occlusion, the full record otherwise
  occlusion duration   annotated duration of the record's occlusion (real part only, without synthetic extension)
"""
from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

from .cv import FoldId
from .data import FS, record_ids, record_path
from .pipeline import Pipeline

SECONDS_PER_DAY = 86400.0


def record_table(pipeline: Pipeline) -> pd.DataFrame:
    """One row per record: participant, N_pos, T_mon [s] and occlusion duration [s]."""
    config = pipeline.config
    rows = []
    for pid in pipeline.participants.participant_id:
        for rid in record_ids(config, pid):
            with np.load(record_path(config, pid, rid)) as z:
                ann = z['annotations']
            on = np.flatnonzero(ann)
            steps = (on[0] if len(on) else len(ann)) / config.data.L   # one step = L samples = delta_t seconds
            rows.append({'participant_id': pid, 'N_pos': int(len(on) > 0), 'T_mon': steps * config.model.delta_t,
                         'occlusion_s': len(on) / FS if len(on) else np.nan})
    return pd.DataFrame(rows)


def _median_iqr(v: Sequence[float], nd: int) -> str:
    q1, med, q3 = np.percentile(np.asarray(v, dtype=float), [25, 50, 75])
    return f'{med:.{nd}f} ({q1:.{nd}f}-{q3:.{nd}f})'


def run(pipeline: Pipeline, folds: Sequence[FoldId]) -> None:
    config = pipeline.config
    rec = record_table(pipeline)
    per_participant = rec.groupby('participant_id').agg(N_pos=('N_pos', 'sum'), T_mon=('T_mon', 'sum'))
    occ = rec.occlusion_s.dropna()
    lines = ['# Dataset description', '',
             f'Participants: {len(per_participant)}',
             f'Records: {len(rec)}; ending in an analysed occlusion: {int(rec.N_pos.sum())}',
             f'Event-free monitored time (T_mon): {rec.T_mon.sum() / 3600:.1f} h ({rec.T_mon.sum() / SECONDS_PER_DAY:.2f} days)',
             f'Analysed occlusions per participant, median (IQR): {_median_iqr(per_participant.N_pos, 1)}',
             f'Occlusion duration [s], median (IQR): {_median_iqr(occ, 1)}; range {occ.min():.1f}-{occ.max():.1f}', '',
             f'## Cross-validation sets over {len(folds)} splits: median (IQR)',
             f'{"Set":12s}{"Participants":>14s}{"N_pos":>22s}{"T_mon [days]":>24s}']
    sizes: Dict[str, list] = {'train': [], 'val': [], 'test': []}
    for fold in folds:
        split = pipeline.split(fold)
        for name in sizes:
            part = per_participant.loc[list(getattr(split, name))]
            sizes[name].append((len(part), part.N_pos.sum(), part.T_mon.sum() / SECONDS_PER_DAY))
    for name, label in (('train', 'Training'), ('val', 'Validation'), ('test', 'Test')):
        n, npos, tmon = np.array(sizes[name], dtype=float).T
        n_text = f'{int(n[0])}' if np.all(n == n[0]) else _median_iqr(n, 0)
        lines.append(f'{label:12s}{n_text:>14s}{_median_iqr(npos, 0):>22s}{_median_iqr(tmon, 1):>24s}')
    out = config.paths.resolve('results_dir')
    out.mkdir(parents=True, exist_ok=True)
    text = '\n'.join(lines)
    (out / 'dataset_description.txt').write_text(text, encoding='utf-8')
    print(text)
