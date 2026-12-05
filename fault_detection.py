"""Vibration-based fault detection for rotating machinery (e.g. drone motors).

Pipeline: synthetic signals -> spectral/statistical features -> anomaly detectors trained on HEALTHY data only
(IsolationForest + autoencoder) -> optional supervised diagnosis (RandomForest) for fault type.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .surrogate import tf_available

FAULTS = ["healthy", "imbalance", "bearing", "looseness"]


# ---- synthetic data -------------------------------------------------------------
def simulate_window(fault: str, rng: np.random.Generator, fs=5000, duration=0.5, rpm=6000.0) -> np.ndarray:
    t = np.arange(0, duration, 1 / fs)
    f0 = rpm / 60.0 * rng.uniform(0.97, 1.03)           # speed jitter
    x = 1.0 * np.sin(2 * np.pi * f0 * t + rng.uniform(0, 2 * np.pi)) + 0.1 * np.sin(2 * np.pi * 2 * f0 * t)
    if fault == "imbalance":
        x += rng.uniform(1.2, 2.5) * np.sin(2 * np.pi * f0 * t)
    elif fault == "bearing":
        bpf = 3.5 * f0
        for t0 in np.arange(0, duration, 1 / bpf):
            m = t >= t0
            x[m] += rng.uniform(0.8, 1.6) * np.exp(-900 * (t[m] - t0)) * np.sin(2 * np.pi * 1500 * (t[m] - t0))
    elif fault == "looseness":
        for h, a in [(3, 0.6), (4, 0.5), (0.5, 0.5)]:
            x += a * rng.uniform(0.7, 1.3) * np.sin(2 * np.pi * h * f0 * t + rng.uniform(0, 6.28))
    return x + rng.normal(0, 0.3, size=t.size)


def band_energy(x, fs, lo, hi):
    spec = np.abs(np.fft.rfft(x)) ** 2 / len(x)
    f = np.fft.rfftfreq(len(x), 1 / fs)
    return float(spec[(f >= lo) & (f < hi)].sum())


def extract_features(x: np.ndarray, fs=5000, rpm=6000.0) -> dict:
    f0 = rpm / 60.0
    rms = float(np.sqrt(np.mean(x**2)))
    spec = np.abs(np.fft.rfft(x)); f = np.fft.rfftfreq(len(x), 1 / fs)
    return {
        "rms": rms, "peak": float(np.max(np.abs(x))), "crest": float(np.max(np.abs(x)) / rms),
        "kurtosis": float(kurtosis(x)), "skew": float(skew(x)),
        "e_0p5x": band_energy(x, fs, 0.4 * f0, 0.6 * f0), "e_1x": band_energy(x, fs, 0.85 * f0, 1.15 * f0),
        "e_2x": band_energy(x, fs, 1.85 * f0, 2.15 * f0), "e_3_4x": band_energy(x, fs, 2.85 * f0, 4.15 * f0),
        "e_high": band_energy(x, fs, 1000, 2000),
        "centroid": float((f * spec).sum() / spec.sum()),
    }


def make_dataset(n_per_class=150, fs=5000, rpm=6000.0, seed=0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for fault in FAULTS:
        for _ in range(n_per_class):
            rows.append({**extract_features(simulate_window(fault, rng, fs, rpm=rpm), fs, rpm), "label": fault})
    return pd.DataFrame(rows)


# ---- detectors -----------------------------------------------------------------------
class AutoencoderDetector:
    """Reconstruction-error anomaly detector. Uses TensorFlow if installed, else sklearn MLP."""

    def __init__(self, bottleneck=3, epochs=300, seed=0):
        self.bottleneck, self.epochs, self.seed = bottleneck, epochs, seed
        self.backend = "tensorflow" if tf_available() else "sklearn"

    def fit(self, X):
        X = np.asarray(X, float)
        if self.backend == "tensorflow":
            import tensorflow as tf
            tf.keras.utils.set_random_seed(self.seed)
            d = X.shape[1]
            self.model = tf.keras.Sequential([
                tf.keras.layers.Input(shape=(d,)),
                tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(self.bottleneck, activation="relu"),
                tf.keras.layers.Dense(16, activation="relu"), tf.keras.layers.Dense(d)])
            self.model.compile("adam", "mse")
            self.model.fit(X, X, epochs=self.epochs, batch_size=32, verbose=0, validation_split=0.1,
                           callbacks=[tf.keras.callbacks.EarlyStopping(patience=25, restore_best_weights=True)])
        else:
            self.model = MLPRegressor(hidden_layer_sizes=(16, self.bottleneck, 16), max_iter=2000, random_state=self.seed).fit(X, X)
        return self

    def score(self, X):
        X = np.asarray(X, float)
        rec = self.model.predict(X, verbose=0) if self.backend == "tensorflow" else self.model.predict(X)
        return np.mean((X - rec) ** 2, axis=1)


class FaultDetector:
    """Train on healthy features only; threshold = quantile of healthy-validation scores."""

    def __init__(self, method="autoencoder", quantile=0.99, seed=0):
        self.method, self.quantile, self.seed = method, quantile, seed

    def fit(self, healthy: pd.DataFrame):
        self.cols = list(healthy.columns)
        # log1p tames the heavy-tailed energy features before scaling
        Z = np.log1p(np.abs(healthy.to_numpy(float)))
        self.sc = StandardScaler().fit(Z); Z = self.sc.transform(Z)
        n_val = max(10, len(Z) // 5)
        tr, val = Z[:-n_val], Z[-n_val:]
        if self.method == "isolation_forest":
            self.m = IsolationForest(n_estimators=300, random_state=self.seed).fit(tr)
        else:
            self.m = AutoencoderDetector(seed=self.seed).fit(tr)
        self.threshold = float(np.quantile(self._raw(val), self.quantile))
        return self

    def _raw(self, Z):
        return -self.m.score_samples(Z) if self.method == "isolation_forest" else self.m.score(Z)

    def score(self, df: pd.DataFrame) -> np.ndarray:
        Z = self.sc.transform(np.log1p(np.abs(df[self.cols].to_numpy(float))))
        return self._raw(Z)

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return self.score(df) > self.threshold


def evaluate_detector(det: FaultDetector, df: pd.DataFrame) -> pd.DataFrame:
    """Detection rate per fault class and false-alarm rate on healthy data."""
    X = df.drop(columns="label")
    flag = det.predict(X)
    out = {lab: float(flag[(df["label"] == lab).to_numpy()].mean()) for lab in FAULTS}
    return pd.DataFrame({"alarm_rate": out}).rename(index={"healthy": "healthy (false alarms)"})


def train_diagnoser(train: pd.DataFrame, test: pd.DataFrame, seed=0):
    clf = RandomForestClassifier(300, random_state=seed).fit(train.drop(columns="label"), train["label"])
    pred = clf.predict(test.drop(columns="label"))
    cm = pd.DataFrame(confusion_matrix(test["label"], pred, labels=FAULTS), index=FAULTS, columns=FAULTS)
    return clf, float((pred == test["label"]).mean()), cm
