# Evidence-Aware Grace Periods for Smartwatch-Based Out-of-Hospital Cardiac Arrest Detection

Code for the comparison of two Bayesian alarm policies for out-of-hospital cardiac arrest (OHCA)
detection from a wrist-worn photoplethysmography (PPG) and accelerometry device. A local alarm on the
wearer's device comes first; the emergency medical services (EMS) are alerted if the wearer does not
cancel it.

- **FDGP (fixed-duration grace period).** A local alarm starts when the posterior odds of an arrest
  exceed a threshold. If the wearer does not cancel it within a fixed grace period, it escalates to an
  EMS alarm.
- **EAGP (evidence-adaptive grace period).** After a local alarm the posterior odds keep being updated
  every second, with the detector output and with the evidence that the wearer has not responded yet,
  S(t − 1)/S(t), where S is the survival function of the wearer's response time. The alarm escalates to
  EMS as soon as the odds pass a threshold. EAGP can also cancel or downgrade an alarm when the odds fall
  below lower thresholds.

**Detector and model.** Both policies run on the same detector output: a causal CNN-LSTM whose
calibrated per-second log-odds increments act as likelihood ratios in a two-state hidden Markov model.

**Optimisation.** The policy parameters are optimised with U-NSGA-III for five objectives:
- local-alarm sensitivity (LA-Se) and false-alarm rate (LA-FAR);
- EMS-alarm sensitivity (EMSA-Se) and false-alarm rate (EMSA-FAR);
- AA-time: the arrest-to-alert time, from arrest onset to the EMS alarm (`EMS_response_time` in the
  code).

An alarm counts as a detection if it starts in the detection window, from 10 s before to 90 s after
the arrest onset.

**Evaluation.** The optimisation runs per fold of 5 × 10-fold cross-validation over participants. The
two policies' Pareto fronts are compared on the held-out participants.

## Data

See [data/README.md](data/README.md) for the two studies, the expected database layout and a
synthetic example (`data/example/dataset.h5`).
- **BECA-S1:** recordings with simulated arrests. Not shared.
- **BECA-S7:** the response-time survival curve. Included.

`config.json` holds every parameter of the experiment, including the data paths.

## Installation

Python 3.9:

```bash
pip install -r requirements.txt
```

Detector training uses TensorFlow 2.10, on a GPU with CUDA 11.2 and cuDNN 8.1 (or on the CPU, slowly).
Simulation and optimisation are CPU-bound (numba).

## Running the experiment

From the repository root, with the BECA-S1 database at `data/beca-s1_wearable_occlusions/dataset.h5`
(or another `paths.data_file`):

```bash
python -m ohca participants                  # anonymised participant table + private id map (output/id_map.json)
python -m ohca records                       # one file per record (output/records/)
python -m ohca detect    --folds all --gpu 0 # detector per fold; detection data for validation and test records
python -m ohca optimize  --folds all         # Pareto sets per fold and policy (validation), re-evaluated on test
python -m ohca analyze                       # statistics and figures (results/)
python -m ohca mechanism --workers 34        # mechanism analysis (results/mechanism*)
```

`python -m ohca all` runs the stages from `records` onward in order.

**Options:**

| Option | Meaning |
|---|---|
| `--folds` | Fold ids `r:k` (repetition, fold), or `all` |
| `--threads` | CPU threads for the simulation kernels |
| `--gpu` / `--cpu` | GPU for the detector, or CPU only |
| `--gpu-mem` | Hard GPU memory limit in MB |
| `--candidates` | Number of detector candidates for the given folds |
| `--workers` | Parallel processes for the mechanism analysis |
| `--config` | Another configuration file |

- **Resumable stages.** Every stage stamps its artifacts with a hash of the configuration sections and
  input files it depends on. A rerun reuses valid artifacts. An artifact made with a different
  configuration raises an error instead of being reused.
- **Several machines or GPUs.** Run separate processes with different `--folds`.
- **Reproducible randomness.** Every random stream is derived from `seed.base_seed` and a purpose key
  (`ohca/rng.py`), so results do not depend on the order of execution or the number of threads.

**Compute for the published run (50 folds):**
- detector: about 1 GPU-hour per fold;
- optimisation: about 28 minutes per policy and fold;
- mechanism analysis: about 6.5 hours on 34 cores. Its per-solution results are cached in
  `output/mechanism/`, so a rerun only redoes the summary.

## Results (`results/`)

| Analysis | Question | Files |
|---|---|---|
| Tier 1 (confirmatory) | Hypervolume of the test fronts: corrected repeated k-fold t-test, one-sided | `tier1_hypervolume.*` |
| Tier 2 (secondary) | C-metric, R2, IGD+ and ε+, Holm-corrected | `tier2_indicators.*` |
| Tier 3: EMSA-FAR vs AA-time | Lowest EMSA-FAR at a given AA-time, at EMSA-Se ≥ 60, 80 and 95% | `tier3_emsa_far_vs_aa_time.*` |
| Tier 3: EMSA-Se sweep | The same at EMSA-Se ≥ 50–90% (all folds, and the same folds at every level), and the change in EAGP's FAR advantage between levels | `tier3_emsa_far_vs_aa_time_by_se.*`, `tier3_emsa_far_vs_aa_time_se_comparison.*` |
| Tier 3: AUC vs AA-time | Area under EMSA-Se vs EMSA-FAR, using only the solutions within a given AA-time | `tier3_emsa_auc_vs_aa_time.*` |
| Tier 3: EMSA-Se vs EMSA-FAR | Highest EMSA-Se at a given EMSA-FAR, at AA-time ≤ 20, 30 and 90 s | `tier3_emsa_se_vs_emsa_far.*` |
| Tier 3: AA-time vs EMSA-Se | Shortest AA-time at a given EMSA-Se, at EMSA-FAR ≤ 0.1, 1 and 10 per day | `tier3_aa_time_vs_emsa_se.*` |
| Tier 3: LA-Se vs LA-FAR | Highest LA-Se at a given LA-FAR | `tier3_la_se_vs_la_far.*` |
| Sensitivity | Tiers 1 and 2 with the objectives normalised to the observed range instead of the clinical limits | `sensitivity_observed_range_*` |
| Mechanism | (A) How often alarms are cancelled automatically. (B) Time from local alarm to EMS alarm with a wearer who does not respond, arrest vs false alarms, with a one-sided test of EAGP's difference | `mechanism*` |
| Descriptive | Per-fold indicators and optimisation runs, indicator violins, empirical attainment differences, Pareto fronts of a representative fold | `indicators_per_fold.csv`, `optimization_per_fold.csv`, `indicator_violins.*`, `eaf_difference.*`, `pareto_fronts_example.*` |

**Tier 3 method.** Every tier-3 analysis uses a two-sided simultaneous 95% confidence band
(single-step max-t, corrected repeated k-fold variance, one family per panel), so either policy can come
out significantly better. Each analysis writes:
- a figure (`.png`, `.pdf`);
- a report (`.txt`);
- the values per grid point (`.xlsx`).

`tier3_summary.*` collects the inference per panel.

**Tests reported in tiers 1 and 2.** These report, besides the primary corrected t-test:
- the Bayesian correlated t-test;
- an uncorrected sign-flip permutation test, as a sensitivity check.

## Repository layout

```
config.json          all parameters
requirements.txt     Python dependencies
data/                study data (see data/README.md)
ohca/
  __main__.py        command line interface
  config.py          typed configuration and stage hashes
  data.py            participants and records
  cv.py              repeated K-fold splits over participants
  detector.py        preprocessing, CNN-LSTM, focal loss, calibration
  detection.py       detector output per record (likelihood-ratio increments)
  kernels.py         policy state machines (FDGP, EAGP) and objective bookkeeping (numba)
  simulation.py      response-time model, record packing, objective evaluator
  optimization.py    U-NSGA-III with hypervolume-based termination, Pareto sets
  metrics.py         objective space and front indicators
  stats.py           corrected repeated k-fold t-test, Bayesian correlated t-test, Holm
  band.py            simultaneous confidence bands
  slices.py          tier 3 analyses
  analysis.py        tiers 1 and 2, sensitivity analysis, descriptive figures
  mechanism.py       mechanism analysis
  plots.py           figures
  pipeline.py        stages per fold
  cache.py           artifacts stamped with the configuration hash
  rng.py             seed tree
```

## License

MIT, see [LICENSE](LICENSE).
