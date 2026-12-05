"""ML surrogate modelling: Latin-hypercube DOE, model zoo (GP / GBM / TF-MLP), CV, selection, UQ."""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import qmc
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_percentage_error, r2_score, mean_squared_error
from sklearn.model_selection import KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# GP hits kernel bounds on near-linear log-space physics; harmless, so keep logs clean
warnings.filterwarnings("ignore", message=".*close to the specified.*bound.*")


# ---- design of experiments -------------------------------------------------------
def latin_hypercube(bounds: dict[str, list[float]], n: int, seed: int = 0) -> pd.DataFrame:
    names = list(bounds)
    lo = np.array([bounds[k][0] for k in names]); hi = np.array([bounds[k][1] for k in names])
    u = qmc.LatinHypercube(d=len(names), seed=seed, optimization="random-cd").random(n)
    return pd.DataFrame(qmc.scale(u, lo, hi), columns=names)


# ---- TensorFlow MLP wrapped as sklearn estimator -----------------------------------
def tf_available() -> bool:
    try:
        import tensorflow  # noqa: F401
        return True
    except Exception:
        return False


class TFMLPRegressor(BaseEstimator, RegressorMixin):
    """Small dense network trained full-batch with a compiled loop + cosine LR decay.

    sklearn-compatible (fit/predict/get_params) so it drops into Pipeline / KFold.
    A hand-written tf.function loop is ~30x faster than model.fit() on the small
    datasets typical of DOE-based surrogates, where Keras per-step overhead dominates.
    """

    def __init__(self, hidden=(32, 32), steps=1500, lr=1e-2, l2=0.0, seed=0):
        self.hidden, self.steps, self.lr, self.l2, self.seed = hidden, steps, lr, l2, seed

    def fit(self, X, y):
        import os
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        import tensorflow as tf
        tf.keras.utils.set_random_seed(self.seed)
        X = np.asarray(X, np.float32); y = np.asarray(y, np.float32)
        if y.ndim == 1: y = y[:, None]
        self.n_outputs_ = y.shape[1]
        self.y_mu_, self.y_sd_ = y.mean(0), y.std(0) + 1e-12
        Xt, yt = tf.constant(X), tf.constant((y - self.y_mu_) / self.y_sd_)
        layers = [tf.keras.layers.Input(shape=(X.shape[1],))]
        layers += [tf.keras.layers.Dense(h, activation="swish") for h in self.hidden]
        layers += [tf.keras.layers.Dense(self.n_outputs_)]
        model = tf.keras.Sequential(layers)
        opt = tf.keras.optimizers.Adam(tf.keras.optimizers.schedules.CosineDecay(self.lr, self.steps, alpha=0.01))
        l2 = self.l2

        @tf.function
        def step():
            with tf.GradientTape() as tape:
                loss = tf.reduce_mean((model(Xt, training=True) - yt) ** 2)
                if l2:
                    loss += l2 * tf.add_n([tf.reduce_sum(w ** 2) for w in model.trainable_variables])
            opt.apply_gradients(zip(tape.gradient(loss, model.trainable_variables), model.trainable_variables))
            return loss

        for _ in range(self.steps):
            self.final_loss_ = float(step())
        self.model_ = model
        return self

    def predict(self, X):
        p = self.model_(np.asarray(X, np.float32), training=False).numpy() * self.y_sd_ + self.y_mu_
        return p[:, 0] if self.n_outputs_ == 1 else p


def model_zoo(n_features: int, include_tf: bool = True) -> dict[str, BaseEstimator]:
    gp_kernel = C(1.0, (1e-3, 1e7)) * Matern(length_scale=np.ones(n_features), nu=2.5) + WhiteKernel(1e-6, (1e-10, 1e-2))
    zoo = {
        "gp": Pipeline([("sc", StandardScaler()),
                        ("m", GaussianProcessRegressor(gp_kernel, normalize_y=True, n_restarts_optimizer=2, random_state=0))]),
        "gbm": Pipeline([("sc", StandardScaler()), ("m", GradientBoostingRegressor(n_estimators=400, max_depth=3, learning_rate=0.05, random_state=0))]),
    }
    if include_tf and tf_available():
        zoo["tf_mlp"] = Pipeline([("sc", StandardScaler()), ("m", TFMLPRegressor())])
    else:
        zoo["mlp_sklearn"] = Pipeline([("sc", StandardScaler()), ("m", MLPRegressor(hidden_layer_sizes=(64, 64), activation="tanh", max_iter=3000, random_state=0))])
    return zoo


# ---- surrogate wrapper -----------------------------------------------------------------
def _metrics(y, p):
    return {"r2": r2_score(y, p), "rmse": float(np.sqrt(mean_squared_error(y, p))), "mape": float(mean_absolute_percentage_error(y, p))}


@dataclass
class SurrogateSuite:
    """One surrogate per target. Features and (strictly positive) targets are log-transformed, which makes
    the power-law physics of beam/aero problems almost linear and hugely improves accuracy per sample."""
    features: list[str]
    targets: list[str]
    log_transform: bool = True
    models: dict = field(default_factory=dict)
    cv_table: pd.DataFrame | None = None
    best: dict = field(default_factory=dict)

    def _fx(self, X):
        X = np.asarray(X[self.features], float)
        return np.log(X) if self.log_transform else X

    def _fy(self, y):
        return np.log(y) if self.log_transform else y

    def _iy(self, y):
        return np.exp(y) if self.log_transform else y

    def cross_validate(self, df: pd.DataFrame, k: int = 5, seed: int = 0, include_tf: bool = True) -> pd.DataFrame:
        X = self._fx(df)
        rows = []
        for tgt in self.targets:
            y = self._fy(df[tgt].to_numpy(float))
            for name, est in model_zoo(len(self.features), include_tf).items():
                preds = np.zeros_like(y)
                for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
                    preds[te] = clone(est).fit(X[tr], y[tr]).predict(X[te])
                m = _metrics(self._iy(y), self._iy(preds))
                rows.append({"target": tgt, "model": name, **m})
        self.cv_table = pd.DataFrame(rows)
        self.best = {t: g.sort_values("mape").iloc[0]["model"] for t, g in self.cv_table.groupby("target")}
        return self.cv_table

    def fit(self, df: pd.DataFrame, include_tf: bool = True):
        if not self.best:
            self.cross_validate(df, include_tf=include_tf)
        X = self._fx(df)
        for tgt in self.targets:
            est = model_zoo(len(self.features), include_tf)[self.best[tgt]]
            self.models[tgt] = est.fit(X, self._fy(df[tgt].to_numpy(float)))
        return self

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._fx(df)
        return pd.DataFrame({t: self._iy(self.models[t].predict(X)) for t in self.targets}, index=df.index)

    def predict_with_uncertainty(self, df: pd.DataFrame, target: str):
        """Predictive mean and 1-sigma (in physical units, via log-normal approx.) - GP models only."""
        pipe = self.models[target]
        gp = pipe.named_steps["m"] if hasattr(pipe, "named_steps") else pipe
        if not isinstance(gp, GaussianProcessRegressor):
            raise ValueError(f"Best model for '{target}' is not a GP; uncertainty unavailable.")
        mu, sd = gp.predict(pipe.named_steps["sc"].transform(self._fx(df)), return_std=True)
        mean = np.exp(mu + 0.5 * sd**2) if self.log_transform else mu
        std = mean * np.sqrt(np.expm1(sd**2)) if self.log_transform else sd
        return mean, std

    def importance(self, df: pd.DataFrame, target: str, seed: int = 0) -> pd.Series:
        X = self._fx(df); y = self._fy(df[target].to_numpy(float))
        r = permutation_importance(self.models[target], X, y, n_repeats=10, random_state=seed)
        return pd.Series(r.importances_mean, index=self.features).sort_values(ascending=False)

    def evaluate_holdout(self, df: pd.DataFrame) -> pd.DataFrame:
        pred = self.predict(df)
        return pd.DataFrame({t: _metrics(df[t].to_numpy(float), pred[t].to_numpy(float)) for t in self.targets}).T

    def save(self, path: str | Path):
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> "SurrogateSuite":
        return joblib.load(path)


def fit_surrogates(df: pd.DataFrame, features, targets, include_tf: bool = True) -> SurrogateSuite:
    return SurrogateSuite(list(features), list(targets)).fit(df, include_tf=include_tf)
