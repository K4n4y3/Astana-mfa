"""Эксперименты для статьи № 1: сравнение базовых методов восстановления ТБО.

Три эксперимента:
  1. Случайное маскирование: скрываем 10/20/30 % известных ячеек «регион × год»
     (2017–2024), 50 повторов, восстанавливаем и сравниваем с правдой.
  2. Leave-one-region-out: скрываем все годы одного региона (главный случай — Астана)
     и восстанавливаем его по остальным регионам.
  3. Проверка 2025 г.: учимся на 2017–2024, предсказываем 2025 г. и сравниваем
     с опубликованными значениями (резкий рост в Астане). «Нормальную» ошибку
     оцениваем бэктестом: так же предсказываем 2019–2024 гг. по предыдущим годам.

Метрики: MAE (тонны) и MAPE (%).

Запуск из корня репозитория:
    python -m src.experiment            # полный прогон (около минуты)
    python -m src.experiment --quick    # быстрый прогон для проверки (5 повторов)
"""
from __future__ import annotations

import argparse
import time

import numpy as np
import pandas as pd

from . import config as C
from .baselines import get_methods, ratio_to_tonnes
from .data_prep import build_panel
from .plots import (plot_availability, plot_case_loro, plot_check_year, plot_masking,
                    plot_series)

NO_FEATURES = "-"


# --------------------------------------------------------------------------- #
# Вспомогательные функции
# --------------------------------------------------------------------------- #
def get_feature_sets(panel: pd.DataFrame) -> dict:
    """Наборы признаков: статистика; статистика + ночные огни (если посчитаны)."""
    sets = {"stat": list(C.FEATURES_STAT)}
    if C.FEATURE_NTL in panel.columns and panel[C.FEATURE_NTL].notna().all():
        sets["stat+ntl"] = list(C.FEATURES_STAT) + [C.FEATURE_NTL]
    return sets


def iterate_models(feature_sets: dict, seed: int = 0, include_interpolation: bool = True):
    """Перебирает пары (метод, набор признаков). Методы без признаков — один раз."""
    for method in get_methods(seed, include_interpolation):
        if method.uses_features:
            for fs_name, feats in feature_sets.items():
                yield method, fs_name, feats
        else:
            yield method, NO_FEATURES, None


def label(method: str, features: str) -> str:
    return method if features == NO_FEATURES else f"{method} [{features}]"


def predict_block(train, test, feature_sets, seed=0, include_interpolation=True, **tags):
    """Все методы на одном разбиении train/test → таблица предсказаний по ячейкам."""
    out = []
    for method, fs_name, feats in iterate_models(feature_sets, seed, include_interpolation):
        ratio = method.fit_predict(train, test, feats)
        out.append(pd.DataFrame({
            **tags,
            "region": test["region"].to_numpy(),
            "year": test["year"].to_numpy(),
            "method": method.name,
            "features": fs_name,
            "y_true": test["msw_t"].to_numpy(),
            "y_pred": ratio_to_tonnes(ratio, test),
        }))
    return pd.concat(out, ignore_index=True)


def environment_info() -> str:
    """Версии Python и библиотек: результаты XGBoost немного зависят от версии."""
    import platform
    from importlib.metadata import PackageNotFoundError, version

    def v(pkg):
        try:
            return version(pkg)
        except PackageNotFoundError:
            return "не установлен"

    pkgs = ("pandas", "numpy", "scikit-learn", "xgboost", "matplotlib")
    return "\n".join([f"python {platform.python_version()}"] + [f"{p} {v(p)}" for p in pkgs])


def add_errors(cells: pd.DataFrame) -> pd.DataFrame:
    cells = cells.copy()
    cells["abs_err_t"] = (cells["y_pred"] - cells["y_true"]).abs()
    cells["ape_pct"] = cells["abs_err_t"] / cells["y_true"] * 100
    cells["log_dev"] = np.log(cells["y_true"] / cells["y_pred"])  # >0: факт выше прогноза
    cells["label"] = [label(m, f) for m, f in zip(cells["method"], cells["features"])]
    return cells


# --------------------------------------------------------------------------- #
# Эксперимент 1. Случайное маскирование
# --------------------------------------------------------------------------- #
def run_random_masking(panel, feature_sets, fractions=None, n_repeats=None, seed=None,
                       verbose=True) -> pd.DataFrame:
    fractions = C.MASK_FRACTIONS if fractions is None else fractions
    n_repeats = C.N_REPEATS if n_repeats is None else n_repeats
    seed = C.SEED if seed is None else seed
    data = panel[panel["year"].between(*C.MASK_YEARS)].reset_index(drop=True)
    rng = np.random.default_rng(seed)
    blocks = []
    for frac in fractions:
        t0 = time.time()
        for rep in range(n_repeats):
            n_test = max(1, int(round(frac * len(data))))
            hidden = np.zeros(len(data), dtype=bool)
            hidden[rng.choice(len(data), size=n_test, replace=False)] = True
            blocks.append(predict_block(data[~hidden], data[hidden], feature_sets,
                                        seed=seed + rep, fraction=frac, repeat=rep))
        if verbose:
            print(f"  маскирование {int(frac * 100)}%: {n_repeats} повторов, "
                  f"{time.time() - t0:.0f} с")
    return add_errors(pd.concat(blocks, ignore_index=True))


def summarize_masking(cells: pd.DataFrame) -> pd.DataFrame:
    """Среднее и разброс метрик по повторам для каждой доли маскирования и метода."""
    per_run = (cells.groupby(["fraction", "repeat", "label"])
                    .agg(mae_t=("abs_err_t", "mean"), mape_pct=("ape_pct", "mean"))
                    .reset_index())
    return (per_run.groupby(["fraction", "label"])
                   .agg(mae_t=("mae_t", "mean"), mae_sd=("mae_t", "std"),
                        mape_pct=("mape_pct", "mean"), mape_sd=("mape_pct", "std"))
                   .reset_index()
                   .sort_values(["fraction", "mape_pct"]))


def masking_by_region(cells: pd.DataFrame) -> pd.DataFrame:
    """MAPE по регионам (по всем случаям, когда регион попадал в скрытые ячейки)."""
    return (cells.pivot_table(index="region", columns="label", values="ape_pct", aggfunc="mean")
                 .round(1))


# --------------------------------------------------------------------------- #
# Эксперимент 2. Leave-one-region-out
# --------------------------------------------------------------------------- #
def run_leave_one_region_out(panel, feature_sets, regions=None, seed=None) -> pd.DataFrame:
    """Скрываем все годы региона и восстанавливаем по остальным регионам.

    Интерполяция здесь не применима (у региона не остаётся своих лет), поэтому не участвует.
    """
    seed = C.SEED if seed is None else seed
    data = panel[panel["year"].between(*C.MASK_YEARS)]
    regions = sorted(data["region"].unique()) if regions is None else regions
    blocks = [predict_block(data[data["region"] != r], data[data["region"] == r],
                            feature_sets, seed=seed, include_interpolation=False,
                            held_out=r)
              for r in regions]
    return add_errors(pd.concat(blocks, ignore_index=True))


def summarize_loro(cells: pd.DataFrame, case_region: str = C.CASE_REGION) -> pd.DataFrame:
    per_region = (cells.groupby(["held_out", "label"])
                       .agg(mae_t=("abs_err_t", "mean"), mape_pct=("ape_pct", "mean"))
                       .reset_index())
    all_regions = (per_region.groupby("label")
                             .agg(mae_all_t=("mae_t", "mean"), mape_all_pct=("mape_pct", "mean")))
    case = (per_region[per_region["held_out"] == case_region]
            .set_index("label")[["mae_t", "mape_pct"]]
            .rename(columns={"mae_t": "mae_case_t", "mape_pct": "mape_case_pct"}))
    return all_regions.join(case).reset_index().sort_values("mape_all_pct")


# --------------------------------------------------------------------------- #
# Эксперимент 3. Бэктест и проверка 2025 г.
# --------------------------------------------------------------------------- #
def run_backtest(panel, feature_sets, first_year=2019, last_year=None, seed=None):
    """Для каждого года Y из [first_year, last_year] учимся на 2017…Y-1 и предсказываем Y.

    Это показывает, какую ошибку методы дают «в обычный год» при прогнозе на год вперёд.
    """
    seed = C.SEED if seed is None else seed
    last_year = C.MASK_YEARS[1] if last_year is None else last_year
    blocks = []
    for y in range(first_year, last_year + 1):
        train = panel[panel["year"].between(C.MASK_YEARS[0], y - 1)]
        test = panel[panel["year"] == y]
        blocks.append(predict_block(train, test, feature_sets, seed=seed, test_year=y))
    return add_errors(pd.concat(blocks, ignore_index=True))


def run_check_year(panel, feature_sets, check_year=None, seed=None) -> pd.DataFrame:
    """Учимся на 2017–2024, предсказываем check_year (по умолчанию 2025) для всех регионов."""
    seed = C.SEED if seed is None else seed
    check_year = C.CHECK_YEAR if check_year is None else check_year
    train = panel[panel["year"].between(*C.MASK_YEARS)]
    test = panel[panel["year"] == check_year]
    return add_errors(predict_block(train, test, feature_sets, seed=seed))


def plausibility(check: pd.DataFrame, backtest: pd.DataFrame,
                 case_region: str = C.CASE_REGION) -> pd.DataFrame:
    """Насколько опубликованное значение города необычно по меркам бэктеста.

    share_backtest_pct — доля регион-лет бэктеста, где факт отклонялся от прогноза
    сильнее (по модулю логарифма отношения), чем у города в проверяемом году.
    Маленькая доля (например, < 5 %) — сигнал проверить данные или методику учёта.
    """
    rows = []
    for lab, g in check.groupby("label"):
        case = g[g["region"] == case_region].iloc[0]
        bt = backtest.loc[backtest["label"] == lab, "log_dev"].abs()
        others = g.loc[g["region"] != case_region, "ape_pct"]
        rows.append({
            "label": lab,
            "reported_t": case["y_true"],
            "predicted_t": case["y_pred"],
            "reported_to_predicted": case["y_true"] / case["y_pred"],
            "ape_case_pct": case["ape_pct"],
            "mape_other_regions_pct": others.mean(),
            "backtest_mape_pct": backtest.loc[backtest["label"] == lab, "ape_pct"].mean(),
            "share_backtest_pct": float((bt >= abs(case["log_dev"])).mean() * 100),
        })
    return pd.DataFrame(rows).sort_values("backtest_mape_pct")


# --------------------------------------------------------------------------- #
# Полный прогон
# --------------------------------------------------------------------------- #
def run_all(quick: bool = False, save: bool = True) -> dict:
    C.RESULTS.mkdir(parents=True, exist_ok=True)
    panel = build_panel()
    feature_sets = get_feature_sets(panel)
    print(f"Панель: строк — {len(panel)}; наборы признаков: {list(feature_sets)}")

    n_repeats = 5 if quick else C.N_REPEATS
    print("1) Случайное маскирование")
    masking_cells = run_random_masking(panel, feature_sets, n_repeats=n_repeats)
    masking_summary = summarize_masking(masking_cells)

    print("2) Leave-one-region-out")
    loro_cells = run_leave_one_region_out(panel, feature_sets)
    loro_summary = summarize_loro(loro_cells)

    print(f"3) Бэктест 2019–{C.MASK_YEARS[1]} и проверка {C.CHECK_YEAR} г.")
    backtest_cells = run_backtest(panel, feature_sets)
    check_cells = run_check_year(panel, feature_sets)
    plaus = plausibility(check_cells, backtest_cells)

    out = {
        "panel": panel,
        "masking_cells": masking_cells, "masking_summary": masking_summary,
        "masking_by_region": masking_by_region(masking_cells),
        "loro_cells": loro_cells, "loro_summary": loro_summary,
        "backtest_cells": backtest_cells, "check_cells": check_cells,
        "plausibility": plaus,
    }
    if save:
        for name in ["masking_summary", "loro_summary", "plausibility"]:
            out[name].round(3).to_csv(C.RESULTS / f"{name}.csv", index=False)
        out["masking_by_region"].to_csv(C.RESULTS / "masking_by_region.csv")
        for name in ["masking_cells", "loro_cells", "backtest_cells", "check_cells"]:
            out[name].round(3).to_csv(C.RESULTS / f"{name}.csv", index=False)
        (C.RESULTS / "environment.txt").write_text(environment_info() + "\n", encoding="utf-8")
        plot_availability(panel, path=C.RESULTS / "fig_availability.png")
        plot_series(panel, path=C.RESULTS / "fig_msw_per_capita.png")
        plot_masking(masking_summary, C.RESULTS / "fig_masking_mape.png")
        plot_case_loro(loro_cells, path=C.RESULTS / "fig_astana_loro.png")
        plot_check_year(plaus, backtest_cells, path=C.RESULTS / "fig_astana_2025.png")
        print(f"Результаты сохранены в {C.RESULTS}")
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true", help="5 повторов вместо 50")
    args = parser.parse_args()
    out = run_all(quick=args.quick)
    pd.set_option("display.width", 160)
    print("\n=== Маскирование: MAPE, % (среднее по повторам) ===")
    print(out["masking_summary"].pivot(index="label", columns="fraction",
                                       values="mape_pct").round(1))
    print("\n=== Leave-one-region-out ===")
    print(out["loro_summary"].round(1).to_string(index=False))
    print(f"\n=== {C.CASE_REGION}, {C.CHECK_YEAR} г.: факт против ожидания ===")
    print(out["plausibility"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
