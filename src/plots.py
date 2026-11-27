"""Графики для статьи (подписи на английском).

Цвета закреплены за методами и не меняются от графика к графику; палитра проверена
на различимость при нарушениях цветового зрения. Значения всех графиков есть
в таблицах results/*.csv.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

INK = "#191919"          # основной текст
INK_2 = "#666666"        # подписи осей, легенда, «усы»
GRID = "#e7e7e7"         # линии сетки
AXIS = "#c2c2c2"         # оси
# Цвет закреплён за методом (а не за местом в рейтинге)
METHOD_COLORS = {"XGBoost": "#257de0", "HistGB": "#257de0", "kNN": "#f47230",
                 "Ridge": "#00b894", "Scaling": "#f2a600", "Interpolation": "#ee7fac"}
FRACTION_COLORS = ["#84b9f3", "#338ced", "#1757ac"]   # 10 / 20 / 30 % — от светлого к тёмному
SINGLE = "#257de0"


def region_en(region: str) -> str:
    meta = pd.read_csv(C.DATA / "regions.csv").set_index("region")["name_en"]
    return meta.get(region, region)


def _style(ax, grid_axis="y"):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, linestyle="-")
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK_2, labelcolor=INK_2, length=0)
    ax.yaxis.label.set_color(INK_2)
    ax.xaxis.label.set_color(INK_2)
    ax.title.set_color(INK)


def _thousands(ax):
    from matplotlib.ticker import FuncFormatter
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))


def plot_masking(summary: pd.DataFrame, path=None):
    """MAPE по методам при скрытии 10/20/30 % ячеек; «усы» — разброс по повторам (±1 SD)."""
    import matplotlib.pyplot as plt
    labels = summary.groupby("label")["mape_pct"].mean().sort_values().index.tolist()
    fractions = sorted(summary["fraction"].unique())
    x = np.arange(len(labels))
    slot = 0.6 / len(fractions)
    fig, ax = plt.subplots(figsize=(max(6.5, 1.15 * len(labels) + 2), 4.2))
    for i, frac in enumerate(fractions):
        s = summary[summary["fraction"] == frac].set_index("label").loc[labels]
        ax.bar(x + (i - (len(fractions) - 1) / 2) * slot, s["mape_pct"], slot * 0.9,
               color=FRACTION_COLORS[i % len(FRACTION_COLORS)],
               yerr=s["mape_sd"], error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 2},
               label=f"{int(round(frac * 100))}% of cells hidden")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("MAPE, % (mean ± SD over repeats)")
    ax.set_title(f"Random masking of region-year cells, {C.MASK_YEARS[0]}–{C.MASK_YEARS[1]}",
                 loc="left")
    _style(ax)
    ax.legend(frameon=False, labelcolor=INK_2)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def plot_case_loro(cells: pd.DataFrame, case_region: str = C.CASE_REGION,
                   features: str | None = None, path=None):
    """Город скрыт во все годы: опубликованные значения против восстановленных."""
    import matplotlib.pyplot as plt
    case = cells[cells["held_out"] == case_region]
    if features is None:  # самый полный набор признаков из имеющихся
        feats = [f for f in case["features"].unique() if f != "-"]
        features = max(feats, key=len) if feats else "-"
    case = case[case["features"].isin([features, "-"])]
    truth = case.drop_duplicates("year").sort_values("year")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for method in ["Scaling", "Ridge", "kNN", "XGBoost", "HistGB"]:
        g = case[case["method"] == method].sort_values("year")
        if g.empty:
            continue
        name = method if method == "Scaling" else f"{method} [{features}]"
        ax.plot(g["year"], g["y_pred"] / 1000, "-o", color=METHOD_COLORS[method], lw=2,
                ms=5, mec="white", mew=1.2, label=name)
    ax.plot(truth["year"], truth["y_true"] / 1000, "-o", color=INK, lw=2.5, ms=6,
            mec="white", mew=1.2, label="Reported", zorder=5)
    ax.set_ylabel("Collected MSW, thousand t")
    ax.set_title(f"Leave-one-region-out: {region_en(case_region)} hidden in all years",
                 loc="left")
    ax.set_xticks(truth["year"])
    _style(ax, grid_axis="y")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def plot_check_year(plaus: pd.DataFrame, backtest: pd.DataFrame, check_year=None,
                    case_region: str = C.CASE_REGION, path=None):
    """Опубликованное значение города против ожидаемого; «усы» — 90 % ошибок бэктеста."""
    import matplotlib.pyplot as plt
    check_year = C.CHECK_YEAR if check_year is None else check_year
    p = plaus.sort_values("backtest_mape_pct")
    q90 = np.array([backtest.loc[backtest["label"] == lab, "log_dev"].abs().quantile(0.9)
                    for lab in p["label"]])
    pred = p["predicted_t"].to_numpy() / 1000
    yerr = [pred - pred * np.exp(-q90), pred * np.exp(q90) - pred]
    reported = p["reported_t"].iloc[0] / 1000
    fig, ax = plt.subplots(figsize=(max(6.5, 1.1 * len(p) + 2), 4.2))
    x = np.arange(len(p))
    ax.bar(x, pred, 0.5, color=SINGLE, yerr=yerr,
           error_kw={"ecolor": INK_2, "elinewidth": 1, "capsize": 3},
           label="Expected (whiskers: 90% of backtest errors)")
    ax.axhline(reported, color=INK, lw=2,
               label=f"Reported {check_year}: {reported:,.0f} thousand t")
    ax.set_xticks(x)
    ax.set_xticklabels(p["label"], rotation=20, ha="right")
    ax.set_ylabel("Collected MSW, thousand t")
    ax.set_title(f"{region_en(case_region)}, {check_year}: reported vs expected", loc="left")
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def plot_series(panel: pd.DataFrame, regions=None, path=None):
    """ТБО на душу (кг/чел. в год): выбранные регионы на фоне остальных (серым)."""
    import matplotlib.pyplot as plt
    regions = [C.CASE_REGION, "Г.АЛМАТЫ", "Г.ШЫМКЕНТ"] if regions is None else regions
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for unit, g in panel.groupby("unit"):
        if g["region"].iloc[0] in regions:
            continue
        ax.plot(g["year"], g["msw_pc"], color="#cfcfcf", lw=1, zorder=1)
    nat = panel.drop_duplicates("year").sort_values("year")
    ax.plot(nat["year"], nat["nat_msw_pc"], color=INK, lw=2, label="Kazakhstan (average)",
            zorder=4)
    for i, r in enumerate(regions):
        g = panel[panel["region"] == r].sort_values("year")
        ax.plot(g["year"], g["msw_pc"], "-o", color=colors[i % len(colors)], lw=2, ms=5,
                mec="white", mew=1.2, label=region_en(r), zorder=5)
    ax.plot([], [], color="#cfcfcf", lw=1, label="Other regions")
    ax.set_ylabel("Collected MSW, kg per capita")
    ax.set_title("Collected municipal solid waste per capita", loc="left")
    ax.set_xticks(sorted(panel["year"].unique()))
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_2)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


FEATURE_TITLES = {
    "urban_share": "Urban population share",
    "log_income_rel": "ln(income per capita / national)",
    "log_grp_rel": "ln(GRP per capita / national)",
    "log_housing_rel": "ln(housing per capita / national)",
    "log_ntl_rel": "ln(night lights per capita / national)",
}


def plot_feature_scatter(panel: pd.DataFrame, features=None, case_region: str = C.CASE_REGION,
                         path=None):
    """ln(ТБО на душу / среднее по РК) против каждого признака; город выделен."""
    import matplotlib.pyplot as plt
    features = [f for f in FEATURE_TITLES if f in panel.columns] if features is None else features
    n = len(features)
    fig, axes = plt.subplots(1, n, figsize=(3.2 * n, 3.4), sharey=True)
    axes = np.atleast_1d(axes)
    case = panel["region"] == case_region
    for ax, f in zip(axes, features):
        ax.scatter(panel.loc[~case, f], panel.loc[~case, "log_ratio"], s=22, color=SINGLE,
                   alpha=0.6, edgecolor="white", linewidth=0.8, label="Other region-years")
        ax.scatter(panel.loc[case, f], panel.loc[case, "log_ratio"], s=30, color=INK,
                   edgecolor="white", linewidth=0.8, label=region_en(case_region))
        r = panel[[f, "log_ratio"]].corr().iloc[0, 1]
        ax.set_title(f"{FEATURE_TITLES.get(f, f)}\nr = {r:.2f}", fontsize=9, loc="left")
        _style(ax, grid_axis="both")
    axes[0].set_ylabel("ln(MSW per capita / national)")
    axes[0].legend(frameon=False, fontsize=8, labelcolor=INK_2, loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig


def plot_availability(panel: pd.DataFrame, path=None):
    """Карта наличия данных «регион × год» (пустые клетки — региона в этом году не было)."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    tab = (panel.assign(v=1).pivot_table(index="region", columns="year", values="v",
                                          aggfunc="sum").fillna(0))
    tab.index = [region_en(r) for r in tab.index]
    tab = tab.sort_index()
    fig, ax = plt.subplots(figsize=(7, 5.2))
    ax.imshow(tab.to_numpy(), cmap=ListedColormap(["#f4f4f4", "#84b9f3"]), aspect="auto",
              vmin=0, vmax=1)
    ax.set_xticks(range(tab.shape[1]))
    ax.set_xticklabels(tab.columns)
    ax.set_yticks(range(tab.shape[0]))
    ax.set_yticklabels(tab.index, fontsize=8)
    ax.set_xticks(np.arange(-0.5, tab.shape[1]), minor=True)
    ax.set_yticks(np.arange(-0.5, tab.shape[0]), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="both", length=0, colors=INK_2)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Data availability: region × year (blue = reported, grey = region did not exist)",
                 loc="left", color=INK, fontsize=10)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=200)
    return fig
