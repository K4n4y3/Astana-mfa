"""Ночные огни VIIRS по регионам Казахстана через Google Earth Engine (необязательный шаг).

Что считается. Для каждого года берётся годовой композит яркости ночных огней VIIRS
(продукт VNL V2, Elvidge et al., 2021), полоса average_masked — в ней отфильтрованы фон,
горение биомассы и полярные сияния. Газовые факелы на месторождениях могут оставаться —
это стоит помнить для западных областей. Яркость каждого пикселя умножается на его
площадь и суммируется по региону — получается «сумма огней» (sum of lights, SOL).
Границы — FAO GAUL 2025 (современные 20 регионов).

Годы: 2017–2021 — набор ANNUAL_V21, с 2022 г. — ANNUAL_V22. Если годового снимка за
какой-то год ещё нет (на ноябрь 2026 г. — за 2025 г.), год пропускается; при сборке
панели (src/data_prep.py) для него берётся значение предыдущего года.

Результат: data/raw/viirs_sol_gaul2025.csv (region, year, sol, gaul_name, collection).
Запуск: ноутбук notebooks/00_viirs_nightlights.ipynb.
"""
from __future__ import annotations

import re

import pandas as pd

from . import config as C

V21 = "NOAA/VIIRS/DNB/ANNUAL_V21"
V22 = "NOAA/VIIRS/DNB/ANNUAL_V22"
BAND = "average_masked"
GAUL = "FAO/GAUL_SIMPLIFIED_500m/2025/level1"
OUT_FILE = C.RAW / "viirs_sol_gaul2025.csv"

# Фрагменты названий (латиница, в разных транслитерациях) → регион в файлах Taldau.
# Алматы-город и Алматинская область различаются отдельно (см. match_names).
KEYWORDS = [
    (("abai", "abay"), "ОБЛАСТЬ АБАЙ"),
    (("akmol", "aqmol"), "АКМОЛИНСКАЯ ОБЛАСТЬ"),
    (("aktob", "aqtob", "aktyub"), "АКТЮБИНСКАЯ ОБЛАСТЬ"),
    (("astana", "nur sultan", "nursultan"), "Г.АСТАНА"),
    (("atyrau", "atirau"), "АТЫРАУСКАЯ ОБЛАСТЬ"),
    (("west", "batys", "zapad"), "ЗАПАДНО-КАЗАХСТАНСКАЯ ОБЛАСТЬ"),
    (("zhambyl", "jambyl", "zhambul", "dzhambul"), "ЖАМБЫЛСКАЯ ОБЛАСТЬ"),
    (("zhetis", "jetis", "zhetys", "jetys"), "ОБЛАСТЬ ЖЕТІСУ"),
    (("karagand", "qaragand", "karagh", "qaragh"), "КАРАГАНДИНСКАЯ ОБЛАСТЬ"),
    (("kostan", "qostan", "kustan"), "КОСТАНАЙСКАЯ ОБЛАСТЬ"),
    (("kyzylord", "qyzylord", "kzyl"), "КЫЗЫЛОРДИНСКАЯ ОБЛАСТЬ"),
    (("mangy", "mangi", "mangg", "mangist"), "МАНГИСТАУСКАЯ ОБЛАСТЬ"),
    (("pavlod",), "ПАВЛОДАРСКАЯ ОБЛАСТЬ"),
    (("north", "soltust", "sever"), "СЕВЕРО-КАЗАХСТАНСКАЯ ОБЛАСТЬ"),
    (("east", "shygys", "shyghys", "vostoch"), "ВОСТОЧНО-КАЗАХСТАНСКАЯ ОБЛАСТЬ"),
    (("shymkent", "chimkent"), "Г.ШЫМКЕНТ"),
    (("turk",), "ТУРКЕСТАНСКАЯ ОБЛАСТЬ"),
    (("ulyt", "ulut"), "ОБЛАСТЬ ҰЛЫТАУ"),
]
ALMATY_KEYS = ("almat", "alma ata")
CITY_MARKERS = ("city", "qala", "kala", "gorod")
SKIP_KEYS = ("baikon", "baykon", "bayqon", "water")   # Байконур и водоёмы (Waterbody) — не регионы

EXPECTED = [  # 20 регионов в современных границах
    "ОБЛАСТЬ АБАЙ", "АКМОЛИНСКАЯ ОБЛАСТЬ", "АКТЮБИНСКАЯ ОБЛАСТЬ", "АЛМАТИНСКАЯ ОБЛАСТЬ",
    "АТЫРАУСКАЯ ОБЛАСТЬ", "ЗАПАДНО-КАЗАХСТАНСКАЯ ОБЛАСТЬ", "ЖАМБЫЛСКАЯ ОБЛАСТЬ",
    "ОБЛАСТЬ ЖЕТІСУ", "КАРАГАНДИНСКАЯ ОБЛАСТЬ", "КОСТАНАЙСКАЯ ОБЛАСТЬ",
    "КЫЗЫЛОРДИНСКАЯ ОБЛАСТЬ", "МАНГИСТАУСКАЯ ОБЛАСТЬ", "ПАВЛОДАРСКАЯ ОБЛАСТЬ",
    "СЕВЕРО-КАЗАХСТАНСКАЯ ОБЛАСТЬ", "ВОСТОЧНО-КАЗАХСТАНСКАЯ ОБЛАСТЬ", "Г.АСТАНА",
    "Г.АЛМАТЫ", "Г.ШЫМКЕНТ", "ТУРКЕСТАНСКАЯ ОБЛАСТЬ", "ОБЛАСТЬ ҰЛЫТАУ",
]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z]+", " ", name.lower()).strip()


def match_names(names: list[str], areas: dict | None = None) -> dict:
    """Сопоставляет названия GAUL с регионами Taldau. Возвращает {gaul_name: region}.

    Если что-то не сопоставилось однозначно — выдаёт ошибку с подсказкой.
    areas (необязательно) — площади полигонов: если два «Алматы» не различаются
    по названию, городом считается меньший.
    """
    mapping, almaty, unmatched = {}, [], []
    for name in names:
        n = _norm(name)
        if any(k in n for k in SKIP_KEYS):
            continue
        if any(k in n for k in ALMATY_KEYS):
            almaty.append(name)
            continue
        hits = [region for keys, region in KEYWORDS if any(k in n for k in keys)]
        if len(hits) == 1:
            mapping[name] = hits[0]
        else:
            unmatched.append((name, hits))
    if len(almaty) == 2:
        city = [a for a in almaty if any(m in _norm(a) for m in CITY_MARKERS)]
        if len(city) != 1 and areas:
            city = [min(almaty, key=lambda a: areas[a])]
        if len(city) == 1:
            mapping[city[0]] = "Г.АЛМАТЫ"
            mapping[[a for a in almaty if a != city[0]][0]] = "АЛМАТИНСКАЯ ОБЛАСТЬ"
        else:
            unmatched += [(a, []) for a in almaty]
    else:
        unmatched += [(a, []) for a in almaty]

    found = list(mapping.values())
    missing = [r for r in EXPECTED if r not in found]
    doubled = sorted({r for r in found if found.count(r) > 1})
    if unmatched or missing or doubled:
        raise ValueError(
            "Не удалось однозначно сопоставить регионы GAUL и Taldau.\n"
            f"  Названия GAUL: {names}\n  Не распознаны: {unmatched}\n"
            f"  Нет пары у регионов: {missing}\n  Повторы: {doubled}\n"
            "Пришлите этот текст — поправим KEYWORDS в src/viirs_gee.py."
        )
    return mapping


def load_regions():
    """Полигоны регионов Казахстана из FAO GAUL 2025 и их сопоставление с Taldau."""
    import ee
    fc = ee.FeatureCollection(GAUL)
    props = fc.first().propertyNames().getInfo()
    iso_key = next(p for p in props if p.lower() == "iso3_code")
    name_key = next(p for p in props if p.lower() == "gaul1_name")
    kaz = fc.filter(ee.Filter.eq(iso_key, "KAZ"))
    kaz = kaz.map(lambda f: f.set("area_km2", f.geometry().area(1000).divide(1e6)))
    info = kaz.select([name_key, "area_km2"], retainGeometry=False).getInfo()["features"]
    names = [f["properties"][name_key] for f in info]
    areas = {f["properties"][name_key]: f["properties"]["area_km2"] for f in info}
    mapping = match_names(names, areas)
    return kaz, name_key, mapping


def mapping_table(mapping: dict) -> pd.DataFrame:
    return (pd.DataFrame(sorted(mapping.items(), key=lambda kv: kv[1]),
                         columns=["gaul_name", "region"]))


def annual_image(year: int):
    """Годовой снимок за year (или None, если его ещё нет) и имя набора."""
    import ee
    coll = V21 if year <= 2021 else V22
    col = ee.ImageCollection(coll).filterDate(f"{year}-01-01", f"{year + 1}-01-01")
    if col.size().getInfo() == 0:
        return None, coll
    return col.first().select(BAND), coll


def compute_sol(years=range(C.YEAR_MIN, C.YEAR_MAX + 1), verbose: bool = True) -> pd.DataFrame:
    """Сумма огней по регионам за каждый год. Один запрос к Earth Engine на год."""
    import ee
    kaz, name_key, mapping = load_regions()
    rows = []
    for year in years:
        img, coll = annual_image(year)
        if img is None:
            if verbose:
                print(f"{year}: годового снимка нет в {coll} — пропускаем")
            continue
        proj = img.projection().getInfo()
        weighted = img.multiply(ee.Image.pixelArea().divide(1e6))   # нВт/см²/ср × км²
        stats = weighted.reduceRegions(collection=kaz, reducer=ee.Reducer.sum(),
                                       crs=proj["crs"], crsTransform=proj["transform"],
                                       tileScale=4)
        feats = stats.select([name_key, "sum"], retainGeometry=False).getInfo()["features"]
        for f in feats:
            gaul_name = f["properties"][name_key]
            if gaul_name in mapping:
                rows.append({"region": mapping[gaul_name], "year": year,
                             "sol": f["properties"].get("sum"), "gaul_name": gaul_name,
                             "collection": coll})
        if verbose:
            print(f"{year}: готово ({coll})")
    return pd.DataFrame(rows)


def save(df: pd.DataFrame) -> None:
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    df.sort_values(["region", "year"]).to_csv(OUT_FILE, index=False)
    print(f"Сохранено: {OUT_FILE}")
