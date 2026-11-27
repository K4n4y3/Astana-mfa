"""Базовые методы восстановления скрытых значений ТБО «регион × год».

Все методы предсказывают отношение r = (ТБО на душу в регионе) / (ТБО на душу по РК).
Итог по стране в этом году известен, поэтому из r тонны получаются однозначно:
    тонны = r × (ТБО на душу по РК) × население региона / 1000.

Методы:
  Scaling        — r = 1: классическое «масштабирование» (downscaling) по населению.
  Interpolation  — интерполяция r по годам внутри ряда того же региона.
  Ridge          — линейная регрессия с регуляризацией (ln r по признакам).
  kNN            — среднее по k самым похожим регион-годам.
  XGBoost        — градиентный бустинг деревьев (если нет xgboost — HistGradientBoosting).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBRegressor
    HAS_XGB = True
except ImportError:  # запасной вариант без xgboost
    from sklearn.ensemble import HistGradientBoostingRegressor
    HAS_XGB = False

GBM_NAME = "XGBoost" if HAS_XGB else "HistGB"


def ratio_to_tonnes(ratio, df: pd.DataFrame) -> np.ndarray:
    """Переводит предсказанное отношение r в тонны для строк df."""
    return np.asarray(ratio) * df["nat_msw_pc"].to_numpy() * df["pop"].to_numpy() / 1000


class Scaling:
    """r = 1: значение региона = итог по РК × доля региона в населении."""
    name = "Scaling"
    uses_features = False

    def fit_predict(self, train, test, features=None):
        return np.ones(len(test))


class Interpolation:
    """Линейная интерполяция ln r по годам внутри того же ряда (единицы).

    За краями ряда берётся ближайшее известное значение (для 2025 г. это значение 2024 г.,
    то есть «персистентность»). Если у ряда нет ни одного известного года, используется
    Scaling (r = 1); число таких случаев сохраняется в self.n_fallback.
    """
    name = "Interpolation"
    uses_features = False

    def fit_predict(self, train, test, features=None):
        out = np.ones(len(test))
        self.n_fallback = 0
        groups = {u: g.sort_values("year") for u, g in train.groupby("unit")}
        for i, (unit, year) in enumerate(zip(test["unit"], test["year"])):
            g = groups.get(unit)
            if g is None:
                self.n_fallback += 1
                continue
            out[i] = np.exp(np.interp(year, g["year"], g["log_ratio"]))
        return out


class MLModel:
    """Обёртка над моделью scikit-learn: учится предсказывать ln r по признакам."""
    uses_features = True

    def __init__(self, name: str, make_model):
        self.name = name
        self.make_model = make_model

    def fit_predict(self, train, test, features):
        model = self.make_model()
        model.fit(train[features].to_numpy(), train["log_ratio"].to_numpy())
        return np.exp(model.predict(test[features].to_numpy()))


def make_ridge():
    return make_pipeline(StandardScaler(), Ridge(alpha=1.0))


def make_knn():
    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=5, weights="distance"))


def make_gbm(seed: int = 0):
    # Небольшие деревья и малый шаг: данных мало (около 150 строк), важно не переобучиться
    if HAS_XGB:
        return XGBRegressor(n_estimators=300, max_depth=3, learning_rate=0.05,
                            subsample=0.8, colsample_bytree=0.8, min_child_weight=2,
                            random_state=seed, n_jobs=1)
    return HistGradientBoostingRegressor(max_iter=300, max_depth=3, learning_rate=0.05,
                                         min_samples_leaf=5, random_state=seed)


def get_methods(seed: int = 0, include_interpolation: bool = True) -> list:
    methods = [Scaling()]
    if include_interpolation:
        methods.append(Interpolation())
    methods += [
        MLModel("Ridge", make_ridge),
        MLModel("kNN", make_knn),
        MLModel(GBM_NAME, lambda: make_gbm(seed)),
    ]
    return methods
