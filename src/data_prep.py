"""Сборка панели «регион × год» из выгрузок Taldau (и, если есть, ночных огней VIIRS).

Запуск из корня репозитория:  python -m src.data_prep
Результат: data/processed/panel.csv
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Файлы в data/raw (широкий формат: строка = регион, столбцы = годы)
RAW_FILES = {
    "msw_kg": "taldau_msw_kg.csv",                  # собрано коммунальных отходов, кг
    "pop": "taldau_population_avg.csv",             # среднегодовая численность, чел.
    "pop_urban": "taldau_population_urban_avg.csv",  # то же, городская местность
    "income_pc": "taldau_income_pc_month.csv",      # среднедушевые ном. доходы, тенге в месяц
    "grp_pc": "taldau_grp_pc.csv",                  # ВРП (ВВП для РК) на душу, тенге
    "housing_m2": "taldau_housing_m2.csv",          # введено жилья, м² общей площади
}
VIIRS_FILE = C.RAW / "viirs_sol_gaul2025.csv"       # создаётся ноутбуком 00 (необязательно)

# Регионы, от которых в 2022 г. отделились новые области
SPLIT_2022 = {
    "ВОСТОЧНО-КАЗАХСТАНСКАЯ ОБЛАСТЬ": "ОБЛАСТЬ АБАЙ",
    "АЛМАТИНСКАЯ ОБЛАСТЬ": "ОБЛАСТЬ ЖЕТІСУ",
    "КАРАГАНДИНСКАЯ ОБЛАСТЬ": "ОБЛАСТЬ ҰЛЫТАУ",
}
# В 2018 г. Южно-Казахстанская обл. разделена на Туркестанскую обл. и г. Шымкент
SOUTH_KZ = "ЮЖНО-КАЗАХСТАНСКАЯ ОБЛАСТЬ"
SOUTH_KZ_SUCCESSORS = ["Г.ШЫМКЕНТ", "ТУРКЕСТАНСКАЯ ОБЛАСТЬ"]


def read_wide(filename: str, value_name: str) -> pd.DataFrame:
    """Читает широкую таблицу Taldau и превращает её в длинную: region, year, value."""
    wide = pd.read_csv(C.RAW / filename)
    long = wide.melt(id_vars="region", var_name="year", value_name=value_name)
    long["year"] = long["year"].astype(int)
    return long.dropna(subset=[value_name])


def load_long() -> pd.DataFrame:
    """Все показатели Taldau в одной длинной таблице (включая строку по РК)."""
    out = None
    for name, filename in RAW_FILES.items():
        part = read_wide(filename, name)
        out = part if out is None else out.merge(part, on=["region", "year"], how="outer")
    return out.sort_values(["region", "year"]).reset_index(drop=True)


def unit_of(region: str, year: int) -> str:
    """«Единица» ряда: регион в неизменных границах.

    У трёх областей границы изменились в 2022 г., поэтому их ряды до и после 2022 г.
    считаются разными единицами (интерполяция не переходит через разрыв).
    """
    if region in SPLIT_2022:
        return f"{region} (до 2022)" if year < 2022 else f"{region} (с 2022)"
    return region


def load_viirs() -> pd.DataFrame | None:
    """Сумма ночных огней (SOL) в границах статистических регионов каждого года.

    Файл VIIRS посчитан в современных границах (20 регионов). Сумма огней аддитивна,
    поэтому для прошлых лет регионы просто складываются: до 2022 г. ВКО = ВКО + Абай и т.д.,
    в 2017 г. ЮКО = Шымкент + Туркестанская обл.
    """
    if not VIIRS_FILE.exists():
        return None
    v = pd.read_csv(VIIRS_FILE)
    rows = []
    for year, g in v.groupby("year"):
        sol = g.groupby("region")["sol"].sum().to_dict()
        national = float(sum(sol.values()))
        if year < 2022:
            for old, new in SPLIT_2022.items():
                sol[old] = sol.get(old, np.nan) + sol.pop(new, np.nan)
        if year < 2018:
            sol[SOUTH_KZ] = sum(sol.pop(r, np.nan) for r in SOUTH_KZ_SUCCESSORS)
        rows += [(r, int(year), s, national) for r, s in sol.items()]
    return pd.DataFrame(rows, columns=["region", "year", "ntl_sol", "nat_ntl_sol"])


def carry_forward(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Заполняет пропуски признака последним известным значением той же единицы."""
    df = df.sort_values(["unit", "year"]).copy()
    df[f"{col}_filled"] = df[col].isna()
    df[col] = df.groupby("unit")[col].ffill()
    return df


def build_panel(save: bool = True, use_viirs: bool = True) -> pd.DataFrame:
    """Строит панель для экспериментов. Одна строка = регион × год."""
    long = load_long()
    nat = long[long["region"] == C.NATIONAL].set_index("year")
    df = long[long["region"] != C.NATIONAL].copy()

    # Итоги по стране в том же году — они известны, даже когда региональное значение скрыто
    for col in RAW_FILES:
        df[f"nat_{col}"] = df["year"].map(nat[col])

    df = df[(df["year"] >= C.YEAR_MIN) & (df["year"] <= C.YEAR_MAX)]
    df = df.dropna(subset=["msw_kg", "pop"]).copy()

    meta = pd.read_csv(C.DATA / "regions.csv")
    df = df.merge(meta[["region", "name_en", "type"]], on="region", how="left")
    df["unit"] = [unit_of(r, y) for r, y in zip(df["region"], df["year"])]

    # Целевая величина: тонны и удельный показатель (кг на человека в год)
    df["msw_t"] = df["msw_kg"] / 1000
    df["nat_msw_t"] = df["nat_msw_kg"] / 1000
    df["msw_pc"] = df["msw_kg"] / df["pop"]
    df["nat_msw_pc"] = df["nat_msw_kg"] / df["nat_pop"]
    # Отношение к среднему по стране: 1.0 = «как в среднем по РК»
    df["ratio"] = df["msw_pc"] / df["nat_msw_pc"]
    df["log_ratio"] = np.log(df["ratio"])

    # Признаки (относительно среднего по РК в том же году)
    df["urban_share"] = df["pop_urban"] / df["pop"]
    df["log_income_rel"] = np.log(df["income_pc"] / df["nat_income_pc"])
    df["log_grp_rel"] = np.log(df["grp_pc"] / df["nat_grp_pc"])
    housing_pc = df["housing_m2"] / df["pop"]
    nat_housing_pc = df["nat_housing_m2"] / df["nat_pop"]
    df["log_housing_rel"] = np.log(housing_pc / nat_housing_pc)
    df["is_city"] = (df["type"] == "city").astype(int)

    # ВРП за 2025 г. ещё не опубликован → берём отношение 2024 г. (флаг log_grp_rel_filled)
    df = carry_forward(df, "log_grp_rel")

    if use_viirs:
        viirs = load_viirs()
        if viirs is not None:
            df = df.merge(viirs, on=["region", "year"], how="left")
            ntl_pc = df["ntl_sol"] / df["pop"]
            nat_ntl_pc = df["nat_ntl_sol"] / df["nat_pop"]
            df[C.FEATURE_NTL] = np.log(ntl_pc / nat_ntl_pc)
            # Годового снимка за 2025 г. нет → берём значение 2024 г.
            df = carry_forward(df, C.FEATURE_NTL)

    df = df.sort_values(["region", "year"]).reset_index(drop=True)
    if save:
        C.PROCESSED.mkdir(parents=True, exist_ok=True)
        df.to_csv(C.PROCESSED / "panel.csv", index=False)
    return df


def availability_table(df: pd.DataFrame) -> pd.DataFrame:
    """Карта наличия данных: регион × год (1 — есть значение ТБО)."""
    return (df.assign(v=1)
              .pivot_table(index="region", columns="year", values="v", aggfunc="sum")
              .fillna(0).astype(int))


if __name__ == "__main__":
    panel = build_panel()
    print(f"Панель: строк — {len(panel)}, регионов — {panel['region'].nunique()}, "
          f"годы {panel['year'].min()}–{panel['year'].max()}")
    print(f"Сохранено: {C.PROCESSED / 'panel.csv'}")
