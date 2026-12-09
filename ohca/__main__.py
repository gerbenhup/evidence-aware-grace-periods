"""Command line interface.

    python -m ohca segment                                (raw BECA-S1 data -> dataset.h5)
    python -m ohca participants
    python -m ohca records
    python -m ohca detect    --folds 0:0 0:1 ... | all   [--gpu 1] [--cpu]
    python -m ohca optimize  --folds all                  [--threads 16]
    python -m ohca analyze   --folds all
    python -m ohca mechanism --folds all                  [--workers 34]
    python -m ohca robustness --folds all
    python -m ohca describe  --folds all
    python -m ohca all       --folds all                  (records to describe)

Every stage is resumable: valid artifacts (stamped with the configuration hash) are reused and
missing ones are created. Folds can be spread over processes or machines with --folds.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

STAGES = ['segment', 'participants', 'records', 'detect', 'optimize', 'analyze', 'mechanism', 'robustness', 'describe', 'all']


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(prog='python -m ohca')
    parser.add_argument('stage', choices=STAGES)
    parser.add_argument('--folds', nargs='*', default=['all'], help="fold ids 'r:k', or 'all' (default)")
    parser.add_argument('--config', type=Path, default=None, help='configuration file (default: config.json in the project root)')
    parser.add_argument('--threads', type=int, default=None, help='CPU threads for the simulation kernels (default: runtime.threads)')
    parser.add_argument('--gpu', type=int, default=None, help='GPU index for the detector (default: runtime.gpu)')
    parser.add_argument('--gpu-mem', type=int, default=None, help='hard TensorFlow GPU memory limit in MB (default: runtime.gpu_memory_limit_mb)')
    parser.add_argument('--cpu', action='store_true', help='train and apply the detector on the CPU')
    parser.add_argument('--candidates', type=int, default=None, help='detect: number of detector candidates for these folds (default: detector.dm_trials)')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 2), help='mechanism: parallel worker processes (default: all CPUs but 2)')
    parser.add_argument('--quiet', action='store_true')
    args = parser.parse_args(argv)

    from .config import Config
    config = Config.load(args.config)
    threads = args.threads or config.runtime.threads
    # Thread caps must be set before numba and BLAS are imported
    for var in ('NUMBA_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[var] = str(threads)
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')

    import warnings
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    import matplotlib
    matplotlib.use('Agg')

    if args.stage == 'segment':
        from .segmentation import build
        seg = config.segmentation
        build(config.paths.resolve('raw_dir'), config.paths.resolve('data_file'),
              config.paths.resolve('results_dir') / 'population_counts.json', seg.spec(), seg.timezone,
              seg.min_anchored, workers=min(args.workers, 12))
        return

    if args.stage == 'participants':
        from .data import create_participants
        create_participants(config)
        return

    from . import analysis
    from .cv import parse_folds
    from .pipeline import Pipeline

    pipeline = Pipeline(config, progress=not args.quiet)
    folds = parse_folds(config, args.folds)

    if args.stage in ('detect', 'all'):
        from .detector import configure_tensorflow
        gpu = None if args.cpu else (args.gpu if args.gpu is not None else config.runtime.gpu)
        configure_tensorflow(gpu, args.gpu_mem or config.runtime.gpu_memory_limit_mb, threads=threads)

    if args.stage in ('records', 'all'):
        pipeline.records()
    for fold in folds:
        if args.stage in ('detect', 'all'):
            print(f'[{fold.name}] detect')
            pipeline.detect(fold, n_candidates=args.candidates)
        if args.stage in ('optimize', 'all'):
            print(f'[{fold.name}] optimize')
            pipeline.optimize(fold)
    if args.stage in ('analyze', 'all'):
        analysis.run(pipeline, folds)
    if args.stage in ('mechanism', 'all'):
        from . import mechanism
        mechanism.run(pipeline, folds, args.workers)
    if args.stage in ('robustness', 'all'):
        from . import robustness
        robustness.run(pipeline, folds)
    if args.stage in ('describe', 'all'):
        from . import describe
        describe.run(pipeline, pipeline.completed_folds(folds))


if __name__ == '__main__':
    main()
