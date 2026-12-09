"""End-to-end run of every stage on a small synthetic database (python -m pytest -m slow; a few minutes on a CPU).

The database has the BECA-S1 layout (data/README.md) with 10 participants, so that the cross-validation design
(5 folds, 2 test, 4 validation and 4 training participants) can run. The settings of tests/smoke_config.json are
tiny: the run checks that the stages fit together, not the results.
"""
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
FS = 32


def _record(gen: np.random.Generator, minutes: float, occlusion_s: float) -> tuple:
    """X [n, 7] (gain, LED, ambient, PPG, acc x/y/z in counts) and ANN [n]; the occlusion, if any, ends the record."""
    n = int(minutes * 60 * FS)
    t = np.arange(n) / FS
    rate = gen.uniform(1.0, 1.6)
    ppg = 2000 + 800 * np.sin(2 * np.pi * rate * t) + 50 * gen.standard_normal(n)
    ann = np.zeros(n, dtype=np.int64)
    if occlusion_s:
        k = int(occlusion_s * FS)
        ann[-k:] = 1
        ppg[-k:] = 2000 + 50 * gen.standard_normal(k)   # no pulse during the occlusion
    acc = 30 * gen.standard_normal((n, 3))
    acc[: n // 2] *= 0.05                                # the wearer rests in the first half of every record
    acc[:, 2] += 512
    if occlusion_s:
        acc[-k:] = acc[-k:] * 0.1 + [0, 0, 512]          # the wearer stops moving
    x = np.column_stack([np.ones(n), np.ones(n), np.zeros(n), ppg, acc]).astype(np.float32)
    return x, ann


def _database(path: Path, n_participants: int = 10) -> None:
    gen = np.random.default_rng(0)
    with h5py.File(path, 'w') as hf:
        for p in range(n_participants):
            group = hf.create_group(f'participant{p:02d}')
            for r, (minutes, occ) in enumerate(((4, 20.0), (4, 18.0), (5, 0.0))):
                x, ann = _record(gen, minutes, occ)
                rec = group.create_group(f'{r + 1:05d}')
                rec['X'] = x
                rec['ANN'] = ann


@pytest.mark.slow
def test_all_stages(tmp_path):
    _database(tmp_path / 'dataset.h5')
    config = json.loads((ROOT / 'tests' / 'smoke_config.json').read_text(encoding='utf-8'))
    config['paths'].update({'data_file': str(tmp_path / 'dataset.h5'), 'participants_file': str(tmp_path / 'participants.csv'),
                            'output_dir': str(tmp_path / 'output'), 'results_dir': str(tmp_path / 'results'),
                            'user_response_file': str(ROOT / 'data' / 'beca-s7_alarm_response' / 'response_time_survival.csv')})
    config['cv'].update({'k': 5, 'r': 1, 'n_val': 4})
    config_path = tmp_path / 'config.json'
    config_path.write_text(json.dumps(config), encoding='utf-8')
    common = ['--config', str(config_path), '--quiet']

    for stage in (['participants'], ['all', '--cpu', '--threads', '4', '--workers', '2']):   # one process per call, as on the CLI
        subprocess.run([sys.executable, '-m', 'ohca', *stage, *common], cwd=ROOT, check=True)

    results = tmp_path / 'results'
    for name in ('tier1_hypervolume.txt', 'tier2_indicators.txt', 'tier3_summary.txt', 'eaf_difference.pdf',
                 'mechanism.txt', 'dataset_description.txt',
                 'robustness/response_curve_upper/tier1_hypervolume.txt'):
        assert (results / name).exists(), name
