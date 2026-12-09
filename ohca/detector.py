"""OHCA detector: PPG/ACC features -> per-segment cumulative log-odds (CNN encoder + LSTM).

* causal preprocessing (causal filters, trailing rolling windows): the output at step t depends
  only on samples up to the end of step t;
* class-balanced focal loss; temperature-and-bias calibration of the logits on validation
  windows;
* every random choice is seeded: TensorFlow (weights, dropout) and the batch sampler per
  candidate, one fixed validation set per fold shared by all candidates (so the choice of
  the best of `dm_trials` candidates is not driven by random validation batches), and
  separate calibration windows.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Callable, Iterator, List, Optional, Tuple

import numpy as np
import scipy.optimize
from numba import njit, prange
import scipy.signal
import scipy.special

from . import cache
from .config import Config, DetectorConfig
from .data import RecordData

@lru_cache(maxsize=None)
def tensorflow():
    """TensorFlow, imported on first use (only the detector stages need it)."""
    import os
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    return tf


def configure_tensorflow(gpu: Optional[int], memory_limit_mb: Optional[int], threads: Optional[int] = None) -> None:
    """Deterministic ops; one GPU with a hard memory limit (or the CPU with gpu=None); optionally a
    number of CPU threads."""
    tf = tensorflow()
    if threads:
        tf.config.threading.set_intra_op_parallelism_threads(threads)
        tf.config.threading.set_inter_op_parallelism_threads(max(1, threads // 4))
    gpus = tf.config.list_physical_devices('GPU')
    if gpu is None or not gpus:
        tf.config.set_visible_devices([], 'GPU')
    else:
        device = gpus[gpu]
        tf.config.set_visible_devices([device], 'GPU')
        if memory_limit_mb:
            tf.config.set_logical_device_configuration(device, [tf.config.LogicalDeviceConfiguration(memory_limit=memory_limit_mb)])
        else:
            tf.config.experimental.set_memory_growth(device, True)
    tf.config.experimental.enable_op_determinism()


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True)
def _roll_1d(x, w, kind):
    """Statistic of every full trailing window of x (kind 0 mean, 1 population SD, 2 max, 3 min);
    per window the same two-pass computation as numpy, in parallel."""
    m = x.shape[0] - w + 1
    out = np.empty(max(m, 0))
    for i in prange(m):
        if kind == 2 or kind == 3:
            v = x[i]
            for j in range(i + 1, i + w):
                if (kind == 2 and x[j] > v) or (kind == 3 and x[j] < v):
                    v = x[j]
            out[i] = v
        else:
            s = 0.0
            for j in range(i, i + w):
                s += x[j]
            mean = s / w
            if kind == 0:
                out[i] = mean
            else:
                q = 0.0
                for j in range(i, i + w):
                    d = x[j] - mean
                    q += d * d
                out[i] = np.sqrt(q / w)
    return out


_KINDS = {np.mean: 0, np.std: 1, np.max: 2, np.min: 3}


def _rolling(x: np.ndarray, window: int, fn: Callable) -> np.ndarray:
    """Trailing rolling statistic; the first window-1 samples repeat the first full window."""
    x = np.asarray(x)
    if x.ndim == 1 and fn in _KINDS:
        values = _roll_1d(np.ascontiguousarray(x, dtype=np.float64), window, _KINDS[fn])
    else:
        values = fn(np.lib.stride_tricks.sliding_window_view(x, window, axis=0), axis=-1)
    return np.pad(values, ((window - 1, 0),) + ((0, 0),) * (values.ndim - 1), mode='edge')


class Preprocessing:

    def __init__(self, fs: float, ppg_fc, acc_fc: float, sw_window: int, c: float, acc_std: np.ndarray, acc_std_std: float,
                 zcr_mean: float = 0.0, zcr_std: float = 1.0, der_mean: float = 0.0, der_std: float = 1.0) -> None:
        self.fs = fs
        self.ppg_fc = tuple(ppg_fc)
        self.acc_fc = acc_fc
        self.sw_window = sw_window
        self.c = c
        self.acc_std = np.asarray(acc_std)
        self.acc_std_std = acc_std_std
        # zero-crossing rate and waveform sharpness: standardised with training-set mean and SD
        self.zcr_mean, self.zcr_std = zcr_mean, zcr_std
        self.der_mean, self.der_std = der_mean, der_std
        self.sos_ppg = scipy.signal.butter(4, self.ppg_fc, btype='bandpass', output='sos', fs=fs)
        self.sos_acc = scipy.signal.butter(4, acc_fc, btype='highpass', output='sos', fs=fs)

    @staticmethod
    def _filter(sos: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Causal IIR filter started in steady state for the first sample (no start-up transient)."""
        zi = scipy.signal.sosfilt_zi(sos)
        if x.ndim == 1:
            zi = zi * x[0]
        else:
            zi = zi[:, :, None] * x[0][None, None, :]
        return scipy.signal.sosfilt(sos, x, axis=0, zi=zi)[0]

    def filtered(self, signals: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        signals = np.asarray(signals, dtype=np.float64)
        return self._filter(self.sos_ppg, signals[:, 0]), self._filter(self.sos_acc, signals[:, 1:])

    @staticmethod
    def create(records: List[RecordData], cfg: DetectorConfig) -> 'Preprocessing':
        proto = Preprocessing(records[0].fs, cfg.ppg_fc, cfg.acc_fc, cfg.sw_window, 1.0, np.ones(3), 1.0)
        collection_c, collection_acc, collection_acc_std = [], [], []
        moments = np.zeros((2, 3))   # per feature (zcr, sharpness): count, sum, sum of squares
        for record in records:
            signals, annotations = record.fetch()
            ppg_s, acc_s = proto.filtered(signals)
            ppg_pp = _rolling(ppg_s, cfg.sw_window, np.max) - _rolling(ppg_s, cfg.sw_window, np.min)
            acc_norm_std = _rolling(np.sqrt(np.sum(np.square(acc_s), axis=-1)), cfg.sw_window, np.std)
            rest = (acc_norm_std < cfg.acc_std_rest_threshold) & (annotations == 0)
            collection_c.append(ppg_pp[rest])
            collection_acc.append(acc_s)
            collection_acc_std.append(acc_norm_std)
            for row, values in enumerate(proto._ppg_shape(ppg_s)):
                moments[row] += (len(values), values.sum(), np.square(values).sum())
        mean = moments[:, 1] / moments[:, 0]
        sd = np.sqrt(moments[:, 2] / moments[:, 0] - mean ** 2)
        return Preprocessing(
            records[0].fs, cfg.ppg_fc, cfg.acc_fc, cfg.sw_window,
            c=float(np.percentile(np.concatenate(collection_c), cfg.c_percentile)),
            acc_std=np.std(np.concatenate(collection_acc), axis=0),
            acc_std_std=float(np.std(np.concatenate(collection_acc_std))),
            zcr_mean=float(mean[0]), zcr_std=float(sd[0]), der_mean=float(mean[1]), der_std=float(sd[1]),
        )

    def _ppg_shape(self, ppg_s: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Zero-crossing rate (periodicity proxy) and waveform sharpness, unscaled."""
        w = self.sw_window
        ppg_std = _rolling(ppg_s, w, np.std)
        crossings = (np.abs(np.diff(np.sign(ppg_s), prepend=np.sign(ppg_s[0]))) > 0).astype(np.float64)
        zcr = _rolling(crossings, w, np.mean)
        vpg_std = _rolling(np.diff(ppg_s, prepend=ppg_s[0]) * self.fs, w, np.std)
        return zcr, vpg_std / (ppg_std + 1e-10)

    def apply(self, signals: np.ndarray) -> np.ndarray:
        ppg_s, acc_s = self.filtered(signals)
        w = self.sw_window
        ppg_std = _rolling(ppg_s, w, np.std)                                                   # pulsatility amplitude
        ppg_zcr, ppg_der = self._ppg_shape(ppg_s)                                              # periodicity, sharpness
        acc_norm_std = _rolling(np.sqrt(np.sum(np.square(acc_s), axis=-1)), w, np.std)         # motion context
        features = np.column_stack([
            np.arcsinh(ppg_s / self.c),
            acc_s / self.acc_std,
            np.arcsinh(ppg_std / self.c),
            (ppg_zcr - self.zcr_mean) / self.zcr_std,
            (ppg_der - self.der_mean) / self.der_std,
            acc_norm_std / self.acc_std_std,
        ])
        return features.astype(np.float32)

    def to_dict(self) -> dict:
        return {'fs': self.fs, 'ppg_fc': list(self.ppg_fc), 'acc_fc': self.acc_fc, 'sw_window': self.sw_window, 'c': self.c,
                'acc_std': self.acc_std.tolist(), 'acc_std_std': self.acc_std_std,
                'zcr_mean': self.zcr_mean, 'zcr_std': self.zcr_std, 'der_mean': self.der_mean, 'der_std': self.der_std}

    @staticmethod
    def from_dict(d: dict) -> 'Preprocessing':
        return Preprocessing(d['fs'], d['ppg_fc'], d['acc_fc'], d['sw_window'], d['c'], np.array(d['acc_std']), d['acc_std_std'],
                             d['zcr_mean'], d['zcr_std'], d['der_mean'], d['der_std'])


# ---------------------------------------------------------------------------
# Training windows
# ---------------------------------------------------------------------------

class Windows:
    """Balanced random windows: half end inside an occlusion, half anywhere before one."""

    def __init__(self, records: List[RecordData], preprocessing: Preprocessing) -> None:
        self.signals, self.annotations = [], []
        self.neg_ends, self.pos_ends, self.pos_records = [], [], []
        for i, record in enumerate(records):
            signals, annotations = record.fetch()
            self.signals.append(preprocessing.apply(signals))
            self.annotations.append(annotations)
            if record.contains_ohca:
                self.pos_records.append(i)
                self.neg_ends.append(int(np.flatnonzero(annotations)[0]))
            else:
                self.neg_ends.append(len(annotations))
            self.pos_ends.append(len(annotations))
        self.all_records = list(range(len(records)))
        self.C = self.signals[0].shape[-1]
        if not self.pos_records:
            raise ValueError('Training windows need at least one record with an occlusion')

    def batch(self, gen: np.random.Generator, batch_size: int, L: int, ns: int) -> Tuple[np.ndarray, np.ndarray]:
        length = ns * L
        half = batch_size // 2
        # Only records long enough for a window of this length
        pos_records = [i for i in self.pos_records if self.pos_ends[i] >= length]
        all_records = [i for i in self.all_records if self.neg_ends[i] >= length]
        pos = gen.choice(pos_records, size=half, replace=True)
        neg = gen.choice(all_records, size=half, replace=True)
        pos_ends = [int(gen.integers(min(max(self.neg_ends[i] + 1, length), self.pos_ends[i]), self.pos_ends[i] + 1)) for i in pos]
        neg_ends = [int(gen.integers(length, self.neg_ends[i] + 1)) for i in neg]
        records = np.concatenate([pos, neg])
        ends = np.array(pos_ends + neg_ends)
        starts = ends - length
        signals = np.stack([self.signals[i][s:e] for i, s, e in zip(records, starts, ends)]).reshape(batch_size, ns, L, -1)
        targets = np.stack([self.annotations[i][s:e] for i, s, e in zip(records, starts, ends)]).reshape(batch_size, ns, L)
        return signals, targets.mean(axis=-1).astype(np.float32)

    def stream(self, gen: np.random.Generator, cfg: DetectorConfig, L: int, n_batches: Optional[int] = None) -> Iterator:
        if cfg.batch_size % 2:
            raise ValueError('batch_size must be even')
        i = 0
        while n_batches is None or i < n_batches:
            ns = int(gen.integers(cfg.min_ns, cfg.max_ns + 1))
            yield self.batch(gen, cfg.batch_size, L, ns)
            i += 1

    def dataset(self, make_gen: Callable[[], np.random.Generator], cfg: DetectorConfig, L: int, n_batches: Optional[int] = None):
        """tf.data pipeline. With n_batches the dataset is finite and restarts from a fresh
        generator (`make_gen()`) on every iteration, i.e. identical batches every epoch."""
        tf = tensorflow()
        return tf.data.Dataset.from_generator(
            lambda: self.stream(make_gen(), cfg, L, n_batches),
            output_signature=(tf.TensorSpec(shape=(cfg.batch_size, None, L, self.C), dtype=tf.float32),
                              tf.TensorSpec(shape=(cfg.batch_size, None), dtype=tf.float32)),
        ).prefetch(2)


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------

def build_model(L: int, C: int):
    tf = tensorflow()

    class SequenceModel(tf.keras.Model):

        def __init__(self) -> None:
            super().__init__()
            self.L, self.C = L, C
            self.encoder = tf.keras.layers.TimeDistributed(tf.keras.Sequential([
                tf.keras.layers.Conv1D(16, 3, padding='same', activation='relu'),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.MaxPool1D(),
                tf.keras.layers.Conv1D(32, 3, padding='same', activation='relu'),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.Dropout(0.5),
                tf.keras.layers.MaxPool1D(),
                tf.keras.layers.Conv1D(64, 3, padding='same', activation='relu'),
                tf.keras.layers.BatchNormalization(),
                tf.keras.layers.GlobalAveragePooling1D(),
            ]))                                                               # [B, ns, 64]
            self.lstm = tf.keras.layers.LSTM(128, return_sequences=True)     # [B, ns, 128]
            self.decoder = tf.keras.layers.TimeDistributed(tf.keras.layers.Dense(1))  # [B, ns, 1]

        def call(self, inputs, training=None):
            x = self.encoder(inputs, training=training)
            x = self.lstm(x, training=training)
            return self.decoder(x, training=training)[:, :, 0]

    model = SequenceModel()
    model(tf.zeros((1, 1, L, C)))  # build
    return model


def focal_loss(gamma: float):
    """Class-balanced focal binary cross-entropy on logits (weights recomputed per batch)."""
    tf = tensorflow()

    def loss(y_true, y_pred):
        n_total = tf.cast(tf.size(y_true), tf.float32)
        n_pos = tf.maximum(tf.reduce_sum(y_true), 1e-7)
        n_neg = tf.maximum(n_total - n_pos, 1e-7)
        weights = y_true * (n_total / (2.0 * n_pos)) + (1.0 - y_true) * (n_total / (2.0 * n_neg))
        bce = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=y_pred)
        p = tf.sigmoid(y_pred)
        p_t = y_true * p + (1.0 - y_true) * (1.0 - p)
        return tf.reduce_mean(weights * tf.pow(1.0 - p_t, gamma) * bce)

    return loss


# ---------------------------------------------------------------------------
# Calibration
# ---------------------------------------------------------------------------

class Calibration:
    """Temperature and bias scaling of the logits: (z - b) / T, fitted by maximum likelihood.

    The calibrated logit is the log posterior odds of an occlusion under the class balance of the
    calibration data, whose log prior odds are C = log(p / (1 - p)), p the mean target. So the
    log-likelihood ratio of the sensor data is (z - b) / T - C (appendix, Equation D.4)."""

    def __init__(self, T: float, b: float, nll_before: float, nll_after: float, C: float) -> None:
        self.T, self.b, self.nll_before, self.nll_after, self.C = T, b, nll_before, nll_after, C

    def apply(self, z: np.ndarray) -> np.ndarray:
        return (z - self.b) / self.T

    def llr(self, z: np.ndarray) -> np.ndarray:
        """Log-likelihood ratio of all sensor data up to each step."""
        return self.apply(z) - self.C

    @staticmethod
    def fit(z: np.ndarray, y: np.ndarray) -> 'Calibration':
        def nll_and_grad(params):
            tau, b = params
            T = np.exp(tau)
            scaled = (z - b) / T
            nll = -np.mean(y * scipy.special.log_expit(scaled) + (1 - y) * scipy.special.log_expit(-scaled))
            residual = scipy.special.expit(scaled) - y
            return nll, np.array([-np.mean(residual * scaled), -np.mean(residual) / T])

        result = scipy.optimize.minimize(nll_and_grad, x0=np.zeros(2), jac=True, method='L-BFGS-B', options={'gtol': 1e-10, 'ftol': 1e-12})
        p = float(np.mean(y))
        return Calibration(float(np.exp(result.x[0])), float(result.x[1]), float(nll_and_grad(np.zeros(2))[0]), float(result.fun),
                           float(np.log(p / (1 - p))))

    def to_dict(self) -> dict:
        return {'T': self.T, 'b': self.b, 'nll_before': self.nll_before, 'nll_after': self.nll_after, 'C': self.C}


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class Detector:

    def __init__(self, preprocessing: Preprocessing, model, calibration: Calibration, history: dict, L: int) -> None:
        self.preprocessing = preprocessing
        self.model = model
        self.calibration = calibration
        self.history = history
        self.L = L

    def logits(self, signals: np.ndarray) -> np.ndarray:
        """Uncalibrated per-step logits for a whole record ([n_samples, 4] -> [n_steps])."""
        tf = tensorflow()
        x = self.preprocessing.apply(signals)
        x = x.reshape(1, -1, self.L, x.shape[-1])
        return self.model(tf.constant(x), training=False).numpy().ravel().astype(np.float64)

    @staticmethod
    def train(config: Config, train: List[RecordData], val: List[RecordData], seed: int, val_seed: int, calibration_seed: int,
              progress: bool = True) -> 'Detector':
        from tqdm import tqdm
        tf = tensorflow()
        cfg = config.detector
        L = config.data.L
        max_epochs, steps_per_epoch = cfg.max_epochs, cfg.steps_per_epoch
        val_steps, calibration_batches = cfg.val_steps, cfg.calibration_batches

        tf.keras.utils.set_random_seed(seed)
        preprocessing = Preprocessing.create(train, cfg)
        windows_train = Windows(train, preprocessing)
        windows_val = Windows(val, preprocessing)

        train_gen = np.random.Generator(np.random.PCG64(seed))
        ds_train = windows_train.dataset(lambda: train_gen, cfg, L)
        ds_val = windows_val.dataset(lambda: np.random.Generator(np.random.PCG64(val_seed)), cfg, L, n_batches=val_steps)

        model = build_model(L, windows_train.C)
        model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=cfg.learning_rate), loss=focal_loss(cfg.focal_gamma))

        bar = tqdm(total=max_epochs, desc='Detector epochs', unit='epoch', leave=False, disable=not progress)

        class _Progress(tf.keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                bar.update(1)
                bar.set_postfix(loss=f"{logs.get('loss', float('nan')):.4f}", val_loss=f"{logs.get('val_loss', float('nan')):.4f}")

        history = model.fit(
            ds_train, steps_per_epoch=steps_per_epoch, validation_data=ds_val, epochs=max_epochs, verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(patience=cfg.early_stopping_patience, restore_best_weights=True),
                       tf.keras.callbacks.TerminateOnNaN(), _Progress()],
        )
        bar.close()

        z_all, y_all = [], []
        for signals, targets in windows_val.stream(np.random.Generator(np.random.PCG64(calibration_seed)), cfg, L, calibration_batches):
            z_all.append(model(tf.constant(signals), training=False).numpy().ravel())
            y_all.append(targets.ravel())
        calibration = Calibration.fit(np.concatenate(z_all).astype(np.float64), np.concatenate(y_all).astype(np.float64))

        return Detector(preprocessing, model, calibration, {k: [float(v) for v in vs] for k, vs in history.history.items()}, L)

    # ---- persistence --------------------------------------------------------

    def save(self, directory: Path, stage_hash: str) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        self.model.save_weights(str(directory / 'weights.h5'))
        meta = {'L': self.L, 'C': self.model.C, 'history': self.history, 'preprocessing': self.preprocessing.to_dict(),
                'calibration': self.calibration.to_dict()}
        (directory / 'detector.json').write_text(json.dumps(meta, indent=1), encoding='utf-8')
        cache.write_meta(directory / 'detector.json', stage_hash)

    @staticmethod
    def exists(directory: Path, stage_hash: str) -> bool:
        return (directory / 'weights.h5').exists() and cache.is_valid(directory / 'detector.json', stage_hash)

    @staticmethod
    def read_meta(directory: Path) -> dict:
        return json.loads((directory / 'detector.json').read_text(encoding='utf-8'))

    @staticmethod
    def load(directory: Path, stage_hash: Optional[str] = None) -> 'Detector':
        if stage_hash is not None and not Detector.exists(directory, stage_hash):
            raise FileNotFoundError(directory)
        meta = Detector.read_meta(directory)
        model = build_model(meta['L'], meta['C'])
        model.load_weights(str(directory / 'weights.h5'))
        c = meta['calibration']
        return Detector(Preprocessing.from_dict(meta['preprocessing']), model, Calibration(c['T'], c['b'], c['nll_before'], c['nll_after'], c['C']), meta['history'], meta['L'])
