# Evidence-Aware Grace Periods for Smartwatch-Based Out-of-Hospital Cardiac Arrest Detection

Analysis code for the article *Evidence-Aware Grace Periods for Smartwatch-Based Out-of-Hospital Cardiac
Arrest Detection* (Hup et al.). It compares two Bayesian alarm policies for out-of-hospital cardiac arrest
(OHCA) detection from wrist-worn photoplethysmography (PPG) and accelerometry. A local alarm on the wearer's
device comes first; the emergency medical services (EMS) are alerted if the wearer does not cancel it.

- **FDGP (fixed-duration grace period).** A local alarm starts when the posterior odds of an arrest exceed a
  threshold. If the wearer does not cancel it within a fixed grace period, it escalates to an EMS alarm.
- **EAGP (evidence-aware grace period).** During a local alarm the posterior odds keep being updated every
  second, with the sensor evidence and with the evidence that the wearer has not responded yet,
  S(t − 1)/S(t), where S is the survival function of the wearer's response time. The alarm escalates to EMS as
  soon as the odds pass a threshold, and it can be cancelled or downgraded when the odds fall below lower
  thresholds.

Both policies run on the same detector: a causal CNN-LSTM whose calibrated output gives per-second
likelihood-ratio increments for a two-state hidden Markov model. The policy parameters are optimised with
U-NSGA-III for five objectives (LA-Se, LA-FAR, EMSA-Se, EMSA-FAR and the arrest-to-alert time, AA-time) on
validation participants, in 10 × 10-fold cross-validation over participants, and the resulting Pareto fronts
are compared on the held-out test participants.

## Data

See [data/README.md](data/README.md).
- **BECA-S1** (recordings with simulated arrests): not shared. The code expects it as
  `data/beca-s1_wearable_occlusions/dataset.h5` (layout in data/README.md); `data/example/dataset.h5` shows the
  layout with synthetic signals.
- **BECA-S7** (wearers' response times): the aggregate survival curve is included.
- The trained detectors are not shared.

`config.json` holds every parameter of the experiment, including the data paths.

## Installation

Python 3.9:

```bash
pip install -r requirements.txt      # or: pip install -e .[test]
```

Detector training uses TensorFlow 2.10 on a GPU with CUDA 11.2 and cuDNN 8.1 (or, slowly, on the CPU).
Simulation and optimisation are CPU-bound (numba).

## Running the experiment

From the repository root:

```bash
python -m ohca segment                       # raw BECA-S1 exports -> dataset.h5, population counts
python -m ohca participants                  # anonymised participant table (+ private id map)
python -m ohca records                       # one file per record
python -m ohca detect     --folds all --gpu 0
python -m ohca optimize   --folds all        # Pareto sets per split and policy (validation), re-evaluated on test
python -m ohca analyze                       # tiers 1-3, sensitivity analysis, EAF differences
python -m ohca mechanism                     # mechanism analysis
python -m ohca robustness                    # robustness variants (re-simulated test fronts)
python -m ohca describe                      # dataset counts and cross-validation set sizes
```

`python -m ohca all` runs the stages from `records` onward. Options: `--folds` (split ids `r:k`, or `all`),
`--threads` (simulation threads), `--gpu`/`--cpu`/`--gpu-mem` (detector), `--workers` (mechanism processes),
`--config` (another configuration file).

- **Resumable.** Every artifact is stamped with a hash of the configuration sections and input files it
  depends on. A rerun reuses valid artifacts; an artifact made with another configuration is not reused.
- **Parallel.** Folds can be spread over processes or machines with `--folds`.
- **Reproducible randomness.** Every random stream is derived from `seed.base_seed` and a purpose key
  (`ohca/rng.py`), so results do not depend on the order of execution or the number of threads.

**Compute for the published run (100 splits):** detector training about 1 GPU-hour per split; optimisation a
median of about 15 minutes per policy and split; robustness re-simulation about 15 minutes per split; the
analyses together about 15 minutes on 32 cores.

## Manuscript items and outputs (`results/`)

| Manuscript | Stage | Files |
|---|---|---|
| Dataset counts, participant flowchart | `segment`, `describe` | `population_counts.json`, `dataset_description.txt` |
| Table: sizes of the training, validation and test sets | `describe` | `dataset_description.txt` |
| Figures: EMSA-FAR vs AA-time, AA-time vs EMSA-Se, EMSA-Se vs EMSA-FAR, LA-Se vs LA-FAR; Table: simultaneous tests | `analyze` | `tier3_*.{pdf,png,txt,xlsx}`, `tier3_summary.*` |
| Table: summary indicators (hypervolume, C-metric, R2, IGD+, ε+) | `analyze` | `tier1_hypervolume.*`, `tier2_indicators.*` |
| Figure: EAF differences | `analyze` | `eaf_difference.{pdf,png,npz}` |
| Table: sensitivity analysis (observed-range normalisation) | `analyze` | `sensitivity_observed_range_*` |
| Table: robustness analyses | `robustness` | `robustness/<variant>/tier1_hypervolume.*`, `tier2_indicators.*`, `tier3_emsa_far_vs_aa_time.*` |
| Mechanism analysis | `mechanism` | `mechanism.txt`, `mechanism_per_fold.csv` |

`clinical_box_filter.txt` reports how many test operating points fall outside the clinical box, and
`indicators_per_fold.csv` holds the indicator values per split. The participant characteristics tables
(BECA-S1 and BECA-S7) were compiled from the study records, which hold identifying data; they are not produced
by this code. The state-machine and detector diagrams are drawings, not outputs.

## Tests

```bash
python -m pytest                 # unit tests (seconds)
python -m pytest -m slow         # every stage on a small synthetic database (minutes, CPU)
```

## Repository layout

```
config.json          all parameters
pyproject.toml       package metadata and dependencies (also in requirements.txt)
data/                study data (see data/README.md)
ohca/
  __main__.py        command line interface
  config.py          typed configuration and stage hashes
  segmentation.py    raw BECA-S1 data -> records (dataset.h5)
  data.py            participants and records
  cv.py              repeated K-fold splits over participants
  detector.py        preprocessing, CNN-LSTM, focal loss, calibration
  detection.py       detector output per record (likelihood-ratio increments, synthetic extension)
  kernels.py         policy state machines (FDGP, EAGP) and objective bookkeeping (numba)
  simulation.py      wearer-response model, record packing, objective evaluator
  optimization.py    U-NSGA-III with hypervolume-based termination, Pareto sets
  pipeline.py        stages per split
  metrics.py         objective space and front indicators
  stats.py           corrected repeated k-fold t-test, Holm
  band.py            simultaneous confidence bands
  analysis.py        tiers 1 and 2, sensitivity analysis, EAF differences
  slices.py          tier 3 (clinical performance)
  plots.py           figure conventions, EAF-difference figure
  mechanism.py       mechanism analysis
  robustness.py      robustness variants
  describe.py        dataset description
  cache.py           artifacts stamped with the configuration hash
  rng.py             seed tree
tests/               unit tests and the end-to-end smoke test
```

## Citation

See [CITATION.cff](CITATION.cff).

## License

MIT, see [LICENSE](LICENSE).
