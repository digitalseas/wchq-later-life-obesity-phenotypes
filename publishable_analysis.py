from __future__ import annotations

import json
import math
import os
import textwrap
import urllib.request
from urllib.parse import urlencode
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook


ROOT = Path(__file__).resolve().parent
BMI_FILE = ROOT / "WCHQ Obesity Data (4) (1).xlsx"
COMORBIDITY_FILE = ROOT / "WCHQ Obesity Data by ZIP (1).xlsx"
OUT = ROOT / "analysis_outputs"

PRIMARY_YEARS = [2022, 2023, 2024]
SUPPRESSED_UPPER = 10.0
SUPPRESSED_MIDPOINT = 5.0

CONDITION_COLS = [
    "No Complications",
    "Diabetes Only",
    "Hypertension Only",
    "Diabetes + Hypertension",
    "Obesity Only",
    "Obesity + Diabetes",
    "Obesity + Hypertension",
    "Obesity + Diabetes + Hypertension",
]

METRICS = {
    "no_complications": ["No Complications"],
    "diabetes_only": ["Diabetes Only"],
    "hypertension_only": ["Hypertension Only"],
    "diabetes_hypertension": ["Diabetes + Hypertension"],
    "obesity_only": ["Obesity Only"],
    "obesity_diabetes": ["Obesity + Diabetes"],
    "obesity_hypertension": ["Obesity + Hypertension"],
    "triple_burden": ["Obesity + Diabetes + Hypertension"],
    "any_obesity": [
        "Obesity Only",
        "Obesity + Diabetes",
        "Obesity + Hypertension",
        "Obesity + Diabetes + Hypertension",
    ],
    "obesity_complex": [
        "Obesity + Diabetes",
        "Obesity + Hypertension",
        "Obesity + Diabetes + Hypertension",
    ],
    "any_multimorbidity": [
        "Diabetes + Hypertension",
        "Obesity + Diabetes",
        "Obesity + Hypertension",
        "Obesity + Diabetes + Hypertension",
    ],
}

AGE_ORDER = ["18-49", "50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-85"]
BMI_AGE_ORDER = ["18-29", "30-39", "40-49", "50-59", "60-69", "70-79", "80+"]
OLDER_AGE_BANDS = ["50-54", "55-59", "60-64", "65-69", "70-74", "75-79", "80-85"]
AGE_60_PLUS = ["60-64", "65-69", "70-74", "75-79", "80-85"]
AGE_70_PLUS = ["70-74", "75-79", "80-85"]


def ensure_out() -> None:
    OUT.mkdir(exist_ok=True)
    (OUT / "tables").mkdir(exist_ok=True)
    (OUT / "figures").mkdir(exist_ok=True)


def clean_zip(value) -> str | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    if isinstance(value, (int, np.integer)):
        return f"{int(value):05d}"
    if isinstance(value, float):
        return f"{int(value):05d}"
    text = str(value).strip()
    if not text or text.lower() == "nan":
        return None
    if text.endswith(".0"):
        text = text[:-2]
    return text.zfill(5)[:5]


def as_number(value):
    if value is None:
        return np.nan
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not text or text.startswith(">") or text.startswith("<"):
            return np.nan
        try:
            return float(text)
        except ValueError:
            return np.nan
    try:
        return float(value)
    except (TypeError, ValueError):
        return np.nan


def is_suppressed(value) -> bool:
    return isinstance(value, str) and value.strip().startswith((">", "<"))


def pct(value, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return ""
    return f"{100 * value:.{digits}f}%"


def fmt_num(value, digits: int = 1) -> str:
    if value is None or pd.isna(value):
        return ""
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}f}"


def count_pct_text(count: float, denominator: float, digits: int = 1) -> str:
    if count is None or denominator is None or pd.isna(count) or pd.isna(denominator) or denominator == 0:
        return ""
    return f"{count:,.0f} ({pct(count / denominator, digits)})"


def normal_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def two_sided_normal_p(z: float) -> float:
    return math.erfc(abs(z) / math.sqrt(2.0))


def format_p(p_value: float) -> str:
    if pd.isna(p_value):
        return ""
    if p_value < 0.001:
        return "<0.001"
    return f"{p_value:.3f}"


def format_p_text(p_value: float) -> str:
    formatted = format_p(p_value)
    if not formatted:
        return ""
    if formatted.startswith("<"):
        return formatted
    return f"={formatted}"


def two_proportion_test(x1: float, n1: float, x2: float, n2: float) -> dict[str, float]:
    p1 = x1 / n1 if n1 else np.nan
    p2 = x2 / n2 if n2 else np.nan
    pooled = (x1 + x2) / (n1 + n2) if (n1 + n2) else np.nan
    se = math.sqrt(pooled * (1 - pooled) * (1 / n1 + 1 / n2)) if n1 and n2 and 0 < pooled < 1 else np.nan
    z = (p1 - p2) / se if se and not pd.isna(se) else np.nan
    return {
        "p1": p1,
        "p2": p2,
        "difference": p1 - p2,
        "risk_ratio": p1 / p2 if p2 else np.nan,
        "z": z,
        "p_value": two_sided_normal_p(z) if not pd.isna(z) else np.nan,
    }


def cochran_armitage_trend_test(successes: pd.Series, totals: pd.Series, scores: pd.Series) -> dict[str, float]:
    x = successes.astype(float).to_numpy()
    n = totals.astype(float).to_numpy()
    w = scores.astype(float).to_numpy()
    total_n = n.sum()
    total_x = x.sum()
    p_hat = total_x / total_n
    w_bar = np.sum(n * w) / total_n
    numerator = np.sum(w * (x - n * p_hat))
    denominator = math.sqrt(p_hat * (1 - p_hat) * np.sum(n * (w - w_bar) ** 2))
    z = numerator / denominator if denominator else np.nan
    return {
        "z": z,
        "p_value": two_sided_normal_p(z) if not pd.isna(z) else np.nan,
    }


def spearman_approx(x: pd.Series, y: pd.Series) -> dict[str, float]:
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    n = len(d)
    if n < 4:
        return {"n": n, "rho": np.nan, "p_value": np.nan}
    rx = d["x"].rank(method="average")
    ry = d["y"].rank(method="average")
    rho = rx.corr(ry)
    if abs(rho) >= 1:
        p_value = 0.0
    else:
        z = 0.5 * math.log((1 + rho) / (1 - rho)) * math.sqrt(n - 3)
        p_value = two_sided_normal_p(z)
    return {"n": n, "rho": rho, "p_value": p_value}


def distribution_summary(series: pd.Series, label: str) -> dict[str, float | str]:
    values = pd.to_numeric(series, errors="coerce").dropna()
    return {
        "metric": label,
        "n": len(values),
        "mean": values.mean(),
        "sd": values.std(ddof=1),
        "min": values.min(),
        "p25": values.quantile(0.25),
        "median": values.median(),
        "p75": values.quantile(0.75),
        "p90": values.quantile(0.90),
        "max": values.max(),
    }


def write_csv(df: pd.DataFrame, filename: str) -> Path:
    path = OUT / "tables" / filename
    df.to_csv(path, index=False)
    return path


def markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_No rows._"
    d = df.head(max_rows).copy()
    headers = [str(c) for c in d.columns]
    rows = [[str(v) for v in row] for row in d.to_numpy()]
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    out.extend("| " + " | ".join(row) + " |" for row in rows)
    return "\n".join(out)


def percentile_rank(series: pd.Series) -> pd.Series:
    return series.rank(pct=True, method="average")


def load_bmi_severity_long() -> pd.DataFrame:
    wb = load_workbook(BMI_FILE, data_only=True, read_only=True)
    records = []

    # Demographics sheet.
    ws = wb["BMI Over Time_Demographics"]
    for row in ws.iter_rows(min_row=3, values_only=True):
        dim_type, dim_value, bmi_range = row[0], row[1], row[2]
        for year, count_idx, pct_idx in zip([2019, 2020, 2021, 2022, 2023], [3, 5, 7, 9, 11], [4, 6, 8, 10, 12]):
            records.append(
                {
                    "source_sheet": ws.title,
                    "dimension_type": dim_type,
                    "dimension_value": dim_value,
                    "zip": None,
                    "zip_classification": dim_value if dim_type == "Patient ZIP Classification" else None,
                    "county": None,
                    "bmi_range": bmi_range,
                    "year": year,
                    "count": as_number(row[count_idx]),
                    "percent": as_number(row[pct_idx]),
                }
            )

    # County sheet.
    ws = wb["BMI Over Time_County"]
    for row in ws.iter_rows(min_row=3, values_only=True):
        county, bmi_range = row[0], row[1]
        for year, count_idx, pct_idx in zip([2019, 2020, 2021, 2022, 2023], [2, 4, 6, 8, 10], [3, 5, 7, 9, 11]):
            records.append(
                {
                    "source_sheet": ws.title,
                    "dimension_type": "County",
                    "dimension_value": county,
                    "zip": None,
                    "zip_classification": None,
                    "county": county,
                    "bmi_range": bmi_range,
                    "year": year,
                    "count": as_number(row[count_idx]),
                    "percent": as_number(row[pct_idx]),
                }
            )

    # ZIP sheet.
    ws = wb["BMI Over Time_ZIP"]
    for row in ws.iter_rows(min_row=3, values_only=True):
        zip_code, zip_class, bmi_range = clean_zip(row[0]), row[1], row[2]
        for year, count_idx, pct_idx in zip([2019, 2020, 2021, 2022, 2023], [3, 5, 7, 9, 11], [4, 6, 8, 10, 12]):
            records.append(
                {
                    "source_sheet": ws.title,
                    "dimension_type": "ZIP",
                    "dimension_value": zip_code,
                    "zip": zip_code,
                    "zip_classification": zip_class,
                    "county": None,
                    "bmi_range": bmi_range,
                    "year": year,
                    "count": as_number(row[count_idx]),
                    "percent": as_number(row[pct_idx]),
                }
            )

    return pd.DataFrame(records)


def load_trend_demographics_long() -> pd.DataFrame:
    wb = load_workbook(BMI_FILE, data_only=True, read_only=True)
    ws = wb["BMI Pt-level Trend_Demographics"]
    rows = list(ws.iter_rows(values_only=True))

    # 1-indexed row starts in the workbook.
    sections = [
        ("Total Population", 1, 2, 3, 13, [("All", 1, 2)]),
        ("Race/Ethnicity", 16, 17, 18, 28, None),
        ("Geography Groups", 31, 32, 33, 43, None),
        ("Payer Types", 45, 46, 47, 57, None),
        ("Age Groups", 59, 60, 61, 71, None),
        ("Gender", 73, 74, 75, 85, None),
    ]

    records = []
    for section, group_row, _header_row, start_row, end_row, explicit_groups in sections:
        if explicit_groups is None:
            header = rows[group_row - 1]
            groups = []
            for col in range(1, len(header), 2):
                if header[col] is not None:
                    groups.append((str(header[col]).strip(), col, col + 1))
        else:
            groups = explicit_groups
        for row_idx in range(start_row - 1, end_row):
            trend = rows[row_idx][0]
            if not trend:
                continue
            for group_value, count_col, pct_col in groups:
                records.append(
                    {
                        "dimension_type": section,
                        "dimension_value": group_value,
                        "trend_band": trend,
                        "count": as_number(rows[row_idx][count_col]),
                        "percent": as_number(rows[row_idx][pct_col]),
                    }
                )
    return pd.DataFrame(records)


def load_trend_geography_long(sheet_name: str) -> pd.DataFrame:
    wb = load_workbook(BMI_FILE, data_only=True, read_only=True)
    ws = wb[sheet_name]
    header_1 = [x for x in next(ws.iter_rows(min_row=1, max_row=1, values_only=True))]
    records = []

    if sheet_name.endswith("County"):
        id_cols = [("county", 0)]
        first_trend_col = 1
    else:
        id_cols = [("zip", 0), ("zip_classification", 1)]
        first_trend_col = 2

    current_trend = None
    trend_pairs = []
    for col in range(first_trend_col, len(header_1), 2):
        if header_1[col] is not None:
            current_trend = str(header_1[col]).strip()
        if current_trend:
            trend_pairs.append((current_trend, col, col + 1))

    for row in ws.iter_rows(min_row=3, values_only=True):
        base = {}
        for name, col in id_cols:
            base[name] = clean_zip(row[col]) if name == "zip" else row[col]
        for trend, count_col, pct_col in trend_pairs:
            records.append(
                {
                    "source_sheet": sheet_name,
                    **base,
                    "trend_band": trend,
                    "count": as_number(row[count_col]),
                    "percent": as_number(row[pct_col]),
                }
            )
    return pd.DataFrame(records)


def zip_classification_map_from_bmi() -> pd.DataFrame:
    severity = load_bmi_severity_long()
    return (
        severity[severity["source_sheet"].eq("BMI Over Time_ZIP")][["zip", "zip_classification"]]
        .dropna(subset=["zip"])
        .drop_duplicates()
        .sort_values("zip")
    )


def derive_metric_for_row(row: pd.Series, included_cols: list[str]) -> tuple[float, float, float, int]:
    exact_by_col = {c: as_number(row[c]) for c in CONDITION_COLS}
    suppressed_by_col = {c: is_suppressed(row[c]) for c in CONDITION_COLS}
    total_exact = as_number(row["Total"])
    total_suppressed = is_suppressed(row["Total"])

    exact_sum_all = sum(v for v in exact_by_col.values() if not pd.isna(v))
    total_supp_count = sum(suppressed_by_col.values())
    included_exact = sum(exact_by_col[c] for c in included_cols if not pd.isna(exact_by_col[c]))
    included_supp_count = sum(1 for c in included_cols if suppressed_by_col[c])

    if not total_suppressed and not pd.isna(total_exact):
        residual = max(total_exact - exact_sum_all, 0.0)
        lower = included_exact
        upper = included_exact + min(SUPPRESSED_UPPER * included_supp_count, residual)
        if total_supp_count:
            mid_unknown = residual * (included_supp_count / total_supp_count)
        else:
            mid_unknown = 0.0
        mid = included_exact + min(SUPPRESSED_UPPER * included_supp_count, mid_unknown)
    else:
        lower = included_exact
        upper = min(SUPPRESSED_UPPER, included_exact + SUPPRESSED_UPPER * included_supp_count)
        if total_supp_count:
            mid = min(SUPPRESSED_MIDPOINT, included_exact + SUPPRESSED_MIDPOINT * included_supp_count / total_supp_count)
        else:
            mid = included_exact
    return lower, mid, upper, included_supp_count


def prepare_comorbidity(zip_map: pd.DataFrame) -> pd.DataFrame:
    df = pd.read_excel(COMORBIDITY_FILE, sheet_name="Sheet1", dtype=object)
    df["ZIP"] = df["ZIP"].map(clean_zip)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")
    df["Age Band"] = df["Age Band"].astype(str)

    total_low, total_mid, total_high, total_supp = [], [], [], []
    for value in df["Total"]:
        if is_suppressed(value):
            total_low.append(0.0)
            total_mid.append(SUPPRESSED_MIDPOINT)
            total_high.append(SUPPRESSED_UPPER)
            total_supp.append(1)
        else:
            n = as_number(value)
            total_low.append(n)
            total_mid.append(n)
            total_high.append(n)
            total_supp.append(0)
    df["total_low"] = total_low
    df["total_mid"] = total_mid
    df["total_high"] = total_high
    df["total_suppressed"] = total_supp
    df["any_condition_suppressed"] = df[CONDITION_COLS].apply(lambda r: sum(is_suppressed(x) for x in r), axis=1)

    for metric_name, cols in METRICS.items():
        vals = df.apply(lambda r: derive_metric_for_row(r, cols), axis=1)
        df[f"{metric_name}_low"] = [v[0] for v in vals]
        df[f"{metric_name}_mid"] = [v[1] for v in vals]
        df[f"{metric_name}_high"] = [v[2] for v in vals]
        df[f"{metric_name}_suppressed_cells"] = [v[3] for v in vals]

    zmap = zip_map.rename(columns={"zip": "ZIP", "zip_classification": "ZIP Classification"})
    df = df.merge(zmap, on="ZIP", how="left")
    df["ZIP Classification"] = df["ZIP Classification"].fillna("Unmapped ZIP Classification")
    return df


def summarize_comorbidity(df: pd.DataFrame, group_cols: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, group in df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        row["rows"] = len(group)
        row["years_observed"] = group["Year"].nunique()
        row["total_low"] = group["total_low"].sum()
        row["total_mid"] = group["total_mid"].sum()
        row["total_high"] = group["total_high"].sum()
        row["total_suppressed_cells"] = group["total_suppressed"].sum()
        row["condition_suppressed_cells"] = group["any_condition_suppressed"].sum()
        for metric in metrics:
            low = group[f"{metric}_low"].sum()
            mid = group[f"{metric}_mid"].sum()
            high = group[f"{metric}_high"].sum()
            row[f"{metric}_low"] = low
            row[f"{metric}_mid"] = mid
            row[f"{metric}_high"] = high
            row[f"{metric}_suppressed_cells"] = group[f"{metric}_suppressed_cells"].sum()
            row[f"{metric}_rate_low"] = low / row["total_high"] if row["total_high"] else np.nan
            row[f"{metric}_rate_mid"] = mid / row["total_mid"] if row["total_mid"] else np.nan
            row[f"{metric}_rate_high"] = high / row["total_low"] if row["total_low"] else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def add_ratio(df: pd.DataFrame, numerator: str, denominator: str, out_name: str) -> None:
    df[f"{out_name}_mid"] = df[f"{numerator}_mid"] / df[f"{denominator}_mid"].replace(0, np.nan)
    df[f"{out_name}_low"] = df[f"{numerator}_low"] / df[f"{denominator}_high"].replace(0, np.nan)
    df[f"{out_name}_high"] = df[f"{numerator}_high"] / df[f"{denominator}_low"].replace(0, np.nan)


def age_sort_key(age: str) -> int:
    if age in AGE_ORDER:
        return AGE_ORDER.index(age)
    if age in BMI_AGE_ORDER:
        return BMI_AGE_ORDER.index(age)
    if age == "Total":
        return 99
    return 98


def compute_bmi_age_tables(severity: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    age = severity[
        severity["source_sheet"].eq("BMI Over Time_Demographics")
        & severity["dimension_type"].eq("Age")
        & severity["bmi_range"].notna()
    ].copy()
    age["count"] = age["count"].fillna(0)

    rows = []
    for (age_group, year), group in age.groupby(["dimension_value", "year"]):
        denominator = group["count"].sum()
        class1 = group.loc[group["bmi_range"].eq("Class 1 Obesity (BMI 30-34.9)"), "count"].sum()
        class2 = group.loc[group["bmi_range"].eq("Class 2 Obesity (BMI 35 - 39.9)"), "count"].sum()
        class3 = group.loc[group["bmi_range"].eq("Class 3 Obesity (BMI 40+)"), "count"].sum()
        rows.append(
            {
                "age_group": age_group,
                "year": int(year),
                "denominator": denominator,
                "class1_count": class1,
                "class2_count": class2,
                "class3_count": class3,
                "any_obesity_count": class1 + class2 + class3,
                "severe_obesity_count": class2 + class3,
                "class1_rate": class1 / denominator if denominator else np.nan,
                "class2_rate": class2 / denominator if denominator else np.nan,
                "class3_rate": class3 / denominator if denominator else np.nan,
                "any_obesity_rate": (class1 + class2 + class3) / denominator if denominator else np.nan,
                "severe_obesity_rate": (class2 + class3) / denominator if denominator else np.nan,
            }
        )
    by_age = pd.DataFrame(rows)
    by_age["age_sort"] = by_age["age_group"].map(age_sort_key)
    by_age = by_age.sort_values(["age_sort", "year"]).drop(columns=["age_sort"])

    rollup_defs = {
        "50+": ["50-59", "60-69", "70-79", "80+"],
        "60+": ["60-69", "70-79", "80+"],
        "70+": ["70-79", "80+"],
        "80+": ["80+"],
    }
    rollups = []
    for label, groups in rollup_defs.items():
        sub = by_age[by_age["age_group"].isin(groups)]
        for year, group in sub.groupby("year"):
            denominator = group["denominator"].sum()
            class1 = group["class1_count"].sum()
            class2 = group["class2_count"].sum()
            class3 = group["class3_count"].sum()
            rollups.append(
                {
                    "age_rollup": label,
                    "year": int(year),
                    "denominator": denominator,
                    "any_obesity_count": class1 + class2 + class3,
                    "severe_obesity_count": class2 + class3,
                    "class3_count": class3,
                    "any_obesity_rate": (class1 + class2 + class3) / denominator if denominator else np.nan,
                    "severe_obesity_rate": (class2 + class3) / denominator if denominator else np.nan,
                    "class3_rate": class3 / denominator if denominator else np.nan,
                }
            )
    rollups_df = pd.DataFrame(rollups)
    return by_age, rollups_df


def compute_zip_bmi(severity: pd.DataFrame) -> pd.DataFrame:
    z = severity[severity["source_sheet"].eq("BMI Over Time_ZIP")].copy()
    z["count"] = z["count"].fillna(0)
    rows = []
    for (zip_code, zip_class, year), group in z.groupby(["zip", "zip_classification", "year"], dropna=False):
        denominator = group["count"].sum()
        class1 = group.loc[group["bmi_range"].eq("Class 1 Obesity (BMI 30-34.9)"), "count"].sum()
        class2 = group.loc[group["bmi_range"].eq("Class 2 Obesity (BMI 35 - 39.9)"), "count"].sum()
        class3 = group.loc[group["bmi_range"].eq("Class 3 Obesity (BMI 40+)"), "count"].sum()
        rows.append(
            {
                "ZIP": zip_code,
                "ZIP Classification": zip_class,
                "year": int(year),
                "bmi_denominator": denominator,
                "any_obesity_count": class1 + class2 + class3,
                "severe_obesity_count": class2 + class3,
                "class3_count": class3,
                "any_obesity_rate": (class1 + class2 + class3) / denominator if denominator else np.nan,
                "severe_obesity_rate": (class2 + class3) / denominator if denominator else np.nan,
                "class3_rate": class3 / denominator if denominator else np.nan,
            }
        )
    return pd.DataFrame(rows)


def trend_summary(long_df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    meaningful_inc = ["Increased by 3-5", "Increased by 5-10", "Increased by 10+"]
    large_inc = ["Increased by 5-10", "Increased by 10+"]
    meaningful_dec = ["Decreased by 3-5", "Decreased by 5-10", "Decreased by 10+"]
    rows = []
    for key, group in long_df.groupby(group_cols, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(group_cols, key))
        denom = group["count"].fillna(0).sum()
        row["trend_denominator"] = denom
        for name, bands in [
            ("meaningful_bmi_increase", meaningful_inc),
            ("large_bmi_increase", large_inc),
            ("meaningful_bmi_decrease", meaningful_dec),
        ]:
            count = group.loc[group["trend_band"].isin(bands), "count"].fillna(0).sum()
            row[f"{name}_count"] = count
            row[f"{name}_rate"] = count / denom if denom else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def fetch_acs_2022_zcta_population() -> pd.DataFrame:
    cache = OUT / "tables" / "acs_2022_zcta_population.csv"
    if cache.exists():
        return pd.read_csv(cache, dtype={"ZIP": str})
    params = {
        "get": "NAME,B01003_001E",
        "for": "zip code tabulation area:*",
    }
    api_key = os.environ.get("CENSUS_API_KEY")
    if api_key:
        params["key"] = api_key
    url = "https://api.census.gov/data/2022/acs/acs5?" + urlencode(params)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "WCHQ-obesity-analysis/1.0"})
        with urllib.request.urlopen(request, timeout=30) as response:
            payload = json.loads(response.read().decode("utf-8"))
        df = pd.DataFrame(payload[1:], columns=payload[0])
        df = df.rename(columns={"B01003_001E": "acs_2022_total_population", "zip code tabulation area": "ZIP"})
        df["ZIP"] = df["ZIP"].map(clean_zip)
        df["acs_2022_total_population"] = pd.to_numeric(df["acs_2022_total_population"], errors="coerce")
        df = df[["ZIP", "NAME", "acs_2022_total_population"]]
        write_csv(df, "acs_2022_zcta_population.csv")
        return df
    except Exception as exc:  # noqa: BLE001
        print(f"ACS population fetch failed; continuing without Census denominator: {exc}")
        return pd.DataFrame(columns=["ZIP", "NAME", "acs_2022_total_population"])


def fetch_acs_2022_zcta_sdoh() -> pd.DataFrame:
    cache = OUT / "tables" / "acs_2022_zcta_sdoh_deprivation_proxy.csv"
    if cache.exists():
        return pd.read_csv(cache, dtype={"ZIP": str})

    less_than_hs_vars = [f"B15003_{i:03d}E" for i in range(2, 17)]
    variables = [
        "NAME",
        "B01003_001E",
        "B17001_001E",
        "B17001_002E",
        "B19013_001E",
        "B23025_003E",
        "B23025_005E",
        "B15003_001E",
        *less_than_hs_vars,
    ]
    params = {
        "get": ",".join(variables),
        "for": "zip code tabulation area:*",
    }
    api_key = os.environ.get("CENSUS_API_KEY")
    if api_key:
        params["key"] = api_key
    url = "https://api.census.gov/data/2022/acs/acs5?" + urlencode(params)
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "WCHQ-obesity-analysis/1.0"})
        with urllib.request.urlopen(request, timeout=60) as response:
            payload = json.loads(response.read().decode("utf-8"))
        df = pd.DataFrame(payload[1:], columns=payload[0])
        df = df.rename(
            columns={
                "B01003_001E": "acs_2022_total_population",
                "B17001_001E": "poverty_denominator",
                "B17001_002E": "poverty_count",
                "B19013_001E": "median_household_income",
                "B23025_003E": "labor_force",
                "B23025_005E": "unemployed_count",
                "B15003_001E": "education_25plus_denominator",
                "zip code tabulation area": "ZIP",
            }
        )
        df["ZIP"] = df["ZIP"].map(clean_zip)
        numeric_cols = [c for c in df.columns if c not in {"ZIP", "NAME"}]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df["less_than_high_school_count"] = df[less_than_hs_vars].sum(axis=1, min_count=1)
        df["poverty_rate"] = df["poverty_count"] / df["poverty_denominator"].replace(0, np.nan)
        df["unemployment_rate"] = df["unemployed_count"] / df["labor_force"].replace(0, np.nan)
        df["less_than_high_school_rate"] = (
            df["less_than_high_school_count"] / df["education_25plus_denominator"].replace(0, np.nan)
        )
        df.loc[df["median_household_income"].le(0), "median_household_income"] = np.nan
        df["log_median_household_income"] = np.log(df["median_household_income"])

        components = {
            "poverty_z": df["poverty_rate"],
            "unemployment_z": df["unemployment_rate"],
            "low_education_z": df["less_than_high_school_rate"],
            "low_income_z": -df["log_median_household_income"],
        }
        for out_col, series in components.items():
            df[out_col] = (series - series.mean(skipna=True)) / series.std(skipna=True, ddof=1)
        df["acs_deprivation_proxy_z"] = df[
            ["poverty_z", "unemployment_z", "low_education_z", "low_income_z"]
        ].mean(axis=1, skipna=True)
        df["acs_deprivation_proxy_n_components"] = df[
            ["poverty_z", "unemployment_z", "low_education_z", "low_income_z"]
        ].notna().sum(axis=1)
        valid = df["acs_deprivation_proxy_z"].notna()
        df.loc[valid, "acs_deprivation_proxy_percentile"] = df.loc[valid, "acs_deprivation_proxy_z"].rank(pct=True)
        df.loc[valid, "acs_deprivation_proxy_quintile"] = pd.qcut(
            df.loc[valid, "acs_deprivation_proxy_z"],
            5,
            labels=["Q1 least deprived", "Q2", "Q3", "Q4", "Q5 most deprived"],
        ).astype(str)
        keep = [
            "ZIP",
            "NAME",
            "acs_2022_total_population",
            "poverty_rate",
            "median_household_income",
            "unemployment_rate",
            "less_than_high_school_rate",
            "acs_deprivation_proxy_z",
            "acs_deprivation_proxy_percentile",
            "acs_deprivation_proxy_quintile",
            "acs_deprivation_proxy_n_components",
        ]
        df = df[keep]
        write_csv(df, "acs_2022_zcta_sdoh_deprivation_proxy.csv")
        return df
    except Exception as exc:  # noqa: BLE001
        print(f"ACS SDOH fetch failed; continuing without deprivation proxy: {exc}")
        return pd.DataFrame(
            columns=[
                "ZIP",
                "NAME",
                "poverty_rate",
                "median_household_income",
                "unemployment_rate",
                "less_than_high_school_rate",
                "acs_deprivation_proxy_z",
                "acs_deprivation_proxy_percentile",
                "acs_deprivation_proxy_quintile",
            ]
        )


def save_svg_bar(path: Path, title: str, labels: list[str], values: list[float], y_label: str = "Percent") -> None:
    width, height = 860, 430
    left, right, top, bottom = 90, 25, 55, 85
    plot_w, plot_h = width - left - right, height - top - bottom
    clean_values = [0 if pd.isna(v) else float(v) for v in values]
    max_v = max(clean_values) if clean_values else 1
    max_v = max(max_v, 0.01)
    bar_gap = 12
    bar_w = max(14, (plot_w - bar_gap * (len(labels) - 1)) / max(len(labels), 1))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="30" font-family="Arial" font-size="20" font-weight="700">{title}</text>',
        f'<text x="18" y="{top + plot_h/2}" transform="rotate(-90 18,{top + plot_h/2})" font-family="Arial" font-size="12">{y_label}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
    ]
    for tick in range(0, 6):
        val = max_v * tick / 5
        y = top + plot_h - (val / max_v) * plot_h
        parts.append(f'<line x1="{left-5}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{val*100:.0f}%</text>')
    for i, (label, val) in enumerate(zip(labels, clean_values)):
        x = left + i * (bar_w + bar_gap)
        h = (val / max_v) * plot_h
        y = top + plot_h - h
        parts.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="#2f6f73"/>')
        parts.append(f'<text x="{x + bar_w/2:.1f}" y="{y-6:.1f}" text-anchor="middle" font-family="Arial" font-size="11">{val*100:.1f}%</text>')
        wrapped = textwrap.wrap(str(label), width=12)
        for j, piece in enumerate(wrapped[:2]):
            parts.append(f'<text x="{x + bar_w/2:.1f}" y="{top + plot_h + 20 + 14*j}" text-anchor="middle" font-family="Arial" font-size="11">{piece}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def save_svg_multi_line(path: Path, title: str, x_labels: list[str], series: dict[str, list[float]]) -> None:
    width, height = 900, 460
    left, right, top, bottom = 85, 150, 55, 75
    plot_w, plot_h = width - left - right, height - top - bottom
    colors = ["#2f6f73", "#bf5f45", "#5b6fa6", "#8a6d3b", "#4f7f46"]
    vals = [v for values in series.values() for v in values if not pd.isna(v)]
    max_v = max(vals) if vals else 1
    min_v = min(vals) if vals else 0
    min_v = min(0, min_v)
    span = max(max_v - min_v, 0.01)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="30" font-family="Arial" font-size="20" font-weight="700">{title}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
    ]
    for tick in range(0, 6):
        val = min_v + span * tick / 5
        y = top + plot_h - ((val - min_v) / span) * plot_h
        parts.append(f'<line x1="{left-5}" y1="{y:.1f}" x2="{left + plot_w}" y2="{y:.1f}" stroke="#e6e6e6"/>')
        parts.append(f'<text x="{left-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{val*100:.0f}%</text>')
    x_positions = [left + i * plot_w / max(len(x_labels) - 1, 1) for i in range(len(x_labels))]
    for x, label in zip(x_positions, x_labels):
        parts.append(f'<text x="{x:.1f}" y="{top + plot_h + 24}" text-anchor="middle" font-family="Arial" font-size="11">{label}</text>')
    for si, (name, values) in enumerate(series.items()):
        color = colors[si % len(colors)]
        points = []
        for x, val in zip(x_positions, values):
            y = top + plot_h - ((float(val) - min_v) / span) * plot_h
            points.append((x, y))
        d = " ".join([f"{x:.1f},{y:.1f}" for x, y in points])
        parts.append(f'<polyline points="{d}" fill="none" stroke="{color}" stroke-width="3"/>')
        for x, y in points:
            parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>')
        ly = top + 20 + 22 * si
        parts.append(f'<rect x="{left + plot_w + 25}" y="{ly-10}" width="12" height="12" fill="{color}"/>')
        parts.append(f'<text x="{left + plot_w + 43}" y="{ly}" font-family="Arial" font-size="12">{name}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def save_svg_scatter(path: Path, title: str, df: pd.DataFrame, x_col: str, y_col: str, label_col: str) -> None:
    width, height = 880, 480
    left, right, top, bottom = 90, 35, 55, 80
    plot_w, plot_h = width - left - right, height - top - bottom
    d = df[[x_col, y_col, label_col]].dropna().copy()
    if d.empty:
        path.write_text("<svg></svg>")
        return
    x_min, x_max = d[x_col].min(), d[x_col].max()
    y_min, y_max = d[y_col].min(), d[y_col].max()
    x_span = max(x_max - x_min, 0.01)
    y_span = max(y_max - y_min, 0.01)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="30" font-family="Arial" font-size="20" font-weight="700">{title}</text>',
        f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#333"/>',
        f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#333"/>',
        f'<text x="{left + plot_w/2}" y="{height-25}" text-anchor="middle" font-family="Arial" font-size="12">{x_col}</text>',
        f'<text x="18" y="{top + plot_h/2}" transform="rotate(-90 18,{top + plot_h/2})" font-family="Arial" font-size="12">{y_col}</text>',
    ]
    for _, row in d.iterrows():
        x = left + ((row[x_col] - x_min) / x_span) * plot_w
        y = top + plot_h - ((row[y_col] - y_min) / y_span) * plot_h
        parts.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="#2f6f73" opacity="0.72"/>')
    for _, row in d.sort_values(y_col, ascending=False).head(10).iterrows():
        x = left + ((row[x_col] - x_min) / x_span) * plot_w
        y = top + plot_h - ((row[y_col] - y_min) / y_span) * plot_h
        parts.append(f'<text x="{x+6:.1f}" y="{y-6:.1f}" font-family="Arial" font-size="10">{row[label_col]}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts))


def main() -> None:
    ensure_out()

    severity = load_bmi_severity_long()
    trend_demo = load_trend_demographics_long()
    trend_county = load_trend_geography_long("BMI Pt-level Trend_County")
    trend_zip = load_trend_geography_long("BMI Pt-level Trend_ZIP Code")
    zip_map = zip_classification_map_from_bmi()
    comorb = prepare_comorbidity(zip_map)
    census = fetch_acs_2022_zcta_population()
    sdoh = fetch_acs_2022_zcta_sdoh()

    # Save analysis-ready datasets.
    write_csv(severity, "analysis_ready_bmi_severity_long.csv")
    write_csv(trend_demo, "analysis_ready_bmi_trend_demographics_long.csv")
    write_csv(trend_county, "analysis_ready_bmi_trend_county_long.csv")
    write_csv(trend_zip, "analysis_ready_bmi_trend_zip_long.csv")

    # Data quality.
    quality = {
        "bmi_file": str(BMI_FILE.name),
        "comorbidity_file": str(COMORBIDITY_FILE.name),
        "bmi_severity_rows_long": int(len(severity)),
        "trend_demo_rows_long": int(len(trend_demo)),
        "trend_county_rows_long": int(len(trend_county)),
        "trend_zip_rows_long": int(len(trend_zip)),
        "comorbidity_rows": int(len(comorb)),
        "comorbidity_unique_zips": int(comorb["ZIP"].nunique()),
        "zip_classification_map_zips": int(zip_map["zip"].nunique()),
        "comorbidity_mapped_zips": int(comorb.loc[~comorb["ZIP Classification"].eq("Unmapped ZIP Classification"), "ZIP"].nunique()),
        "comorbidity_unmapped_zips": int(comorb.loc[comorb["ZIP Classification"].eq("Unmapped ZIP Classification"), "ZIP"].nunique()),
        "total_suppressed_cells": int(comorb["total_suppressed"].sum()),
        "condition_suppressed_cells": int(comorb["any_condition_suppressed"].sum()),
        "primary_years": PRIMARY_YEARS,
        "census_zcta_rows": int(len(census)),
        "acs_sdoh_zcta_rows": int(len(sdoh)),
    }
    (OUT / "data_quality_summary.json").write_text(json.dumps(quality, indent=2))

    # Comorbidity age phenotype shift.
    primary = comorb[comorb["Year"].isin(PRIMARY_YEARS)].copy()
    age_primary = primary[primary["Age Band"].isin(OLDER_AGE_BANDS)]
    age_profile = summarize_comorbidity(
        age_primary,
        ["Age Band"],
        ["obesity_only", "obesity_diabetes", "obesity_hypertension", "triple_burden", "any_obesity", "obesity_complex", "any_multimorbidity"],
    )
    add_ratio(age_profile, "obesity_only", "any_obesity", "obesity_only_among_obese")
    add_ratio(age_profile, "obesity_complex", "any_obesity", "obesity_complex_among_obese")
    add_ratio(age_profile, "triple_burden", "any_obesity", "triple_burden_among_obese")
    age_profile["age_sort"] = age_profile["Age Band"].map(age_sort_key)
    age_profile = age_profile.sort_values("age_sort").drop(columns=["age_sort"])
    write_csv(age_profile, "table_01_age_phenotype_shift_2022_2024.csv")

    condition_coupling = summarize_comorbidity(
        age_primary,
        ["Age Band"],
        [
            "obesity_only",
            "obesity_diabetes",
            "obesity_hypertension",
            "triple_burden",
            "diabetes_only",
            "hypertension_only",
            "diabetes_hypertension",
            "any_obesity",
            "obesity_complex",
        ],
    )
    condition_coupling["any_diabetes_mid"] = (
        condition_coupling["diabetes_only_mid"]
        + condition_coupling["diabetes_hypertension_mid"]
        + condition_coupling["obesity_diabetes_mid"]
        + condition_coupling["triple_burden_mid"]
    )
    condition_coupling["any_hypertension_mid"] = (
        condition_coupling["hypertension_only_mid"]
        + condition_coupling["diabetes_hypertension_mid"]
        + condition_coupling["obesity_hypertension_mid"]
        + condition_coupling["triple_burden_mid"]
    )
    condition_coupling["diabetes_coupled_mid"] = (
        condition_coupling["diabetes_hypertension_mid"]
        + condition_coupling["obesity_diabetes_mid"]
        + condition_coupling["triple_burden_mid"]
    )
    condition_coupling["hypertension_coupled_mid"] = (
        condition_coupling["diabetes_hypertension_mid"]
        + condition_coupling["obesity_hypertension_mid"]
        + condition_coupling["triple_burden_mid"]
    )
    condition_coupling["obesity_coupled_to_dm_or_htn_rate"] = (
        condition_coupling["obesity_complex_mid"] / condition_coupling["any_obesity_mid"].replace(0, np.nan)
    )
    condition_coupling["diabetes_coupled_to_obesity_or_htn_rate"] = (
        condition_coupling["diabetes_coupled_mid"] / condition_coupling["any_diabetes_mid"].replace(0, np.nan)
    )
    condition_coupling["hypertension_coupled_to_obesity_or_diabetes_rate"] = (
        condition_coupling["hypertension_coupled_mid"] / condition_coupling["any_hypertension_mid"].replace(0, np.nan)
    )
    condition_coupling["triple_burden_among_obesity_rate"] = (
        condition_coupling["triple_burden_mid"] / condition_coupling["any_obesity_mid"].replace(0, np.nan)
    )
    condition_coupling["triple_burden_among_diabetes_rate"] = (
        condition_coupling["triple_burden_mid"] / condition_coupling["any_diabetes_mid"].replace(0, np.nan)
    )
    condition_coupling["triple_burden_among_hypertension_rate"] = (
        condition_coupling["triple_burden_mid"] / condition_coupling["any_hypertension_mid"].replace(0, np.nan)
    )
    condition_coupling["age_sort"] = condition_coupling["Age Band"].map(age_sort_key)
    condition_coupling = condition_coupling.sort_values("age_sort").drop(columns=["age_sort"])
    write_csv(condition_coupling, "table_11_condition_coupling_by_age_2022_2024.csv")

    age_year_profile = summarize_comorbidity(
        age_primary,
        ["Year", "Age Band"],
        ["obesity_only", "obesity_diabetes", "obesity_hypertension", "triple_burden", "any_obesity", "obesity_complex", "any_multimorbidity"],
    )
    add_ratio(age_year_profile, "obesity_complex", "any_obesity", "obesity_complex_among_obese")
    age_year_profile["age_sort"] = age_year_profile["Age Band"].map(age_sort_key)
    age_year_profile = age_year_profile.sort_values(["Year", "age_sort"]).drop(columns=["age_sort"])
    write_csv(age_year_profile, "table_01b_age_year_comorbidity_2022_2024.csv")

    # BMI severity by age.
    bmi_age, bmi_rollups = compute_bmi_age_tables(severity)
    write_csv(bmi_age, "table_02_bmi_severity_by_age_2019_2023.csv")
    write_csv(bmi_rollups, "table_02b_bmi_severity_older_rollups_2019_2023.csv")

    # ZIP classification multimorbidity.
    zip_class_60 = summarize_comorbidity(
        primary[primary["Age Band"].isin(AGE_60_PLUS)],
        ["ZIP Classification"],
        ["any_obesity", "obesity_complex", "triple_burden", "obesity_only"],
    )
    add_ratio(zip_class_60, "obesity_complex", "any_obesity", "obesity_complex_among_obese")
    add_ratio(zip_class_60, "triple_burden", "any_obesity", "triple_burden_among_obese")
    zip_class_60 = zip_class_60.sort_values("triple_burden_rate_mid", ascending=False)
    write_csv(zip_class_60, "table_03_zip_classification_age60plus_2022_2024.csv")

    zip_class_age = summarize_comorbidity(
        primary[primary["Age Band"].isin(OLDER_AGE_BANDS)],
        ["ZIP Classification", "Age Band"],
        ["any_obesity", "obesity_complex", "triple_burden", "obesity_only"],
    )
    zip_class_age["age_sort"] = zip_class_age["Age Band"].map(age_sort_key)
    zip_class_age = zip_class_age.sort_values(["ZIP Classification", "age_sort"]).drop(columns=["age_sort"])
    write_csv(zip_class_age, "table_03b_zip_classification_by_age_2022_2024.csv")

    age_zip_risk_tiers = summarize_comorbidity(
        primary[primary["Age Band"].isin(OLDER_AGE_BANDS)],
        ["ZIP Classification", "Age Band"],
        ["obesity_only", "obesity_diabetes", "obesity_hypertension", "triple_burden", "any_obesity"],
    )
    age_zip_risk_tiers["moderate_risk_mid"] = (
        age_zip_risk_tiers["obesity_diabetes_mid"] + age_zip_risk_tiers["obesity_hypertension_mid"]
    )
    age_zip_risk_tiers["lower_risk_rate_mid"] = (
        age_zip_risk_tiers["obesity_only_mid"] / age_zip_risk_tiers["total_mid"].replace(0, np.nan)
    )
    age_zip_risk_tiers["moderate_risk_rate_mid"] = (
        age_zip_risk_tiers["moderate_risk_mid"] / age_zip_risk_tiers["total_mid"].replace(0, np.nan)
    )
    age_zip_risk_tiers["highest_risk_rate_mid"] = (
        age_zip_risk_tiers["triple_burden_mid"] / age_zip_risk_tiers["total_mid"].replace(0, np.nan)
    )
    age_zip_risk_tiers["lower_risk_among_obese_mid"] = (
        age_zip_risk_tiers["obesity_only_mid"] / age_zip_risk_tiers["any_obesity_mid"].replace(0, np.nan)
    )
    age_zip_risk_tiers["moderate_risk_among_obese_mid"] = (
        age_zip_risk_tiers["moderate_risk_mid"] / age_zip_risk_tiers["any_obesity_mid"].replace(0, np.nan)
    )
    age_zip_risk_tiers["highest_risk_among_obese_mid"] = (
        age_zip_risk_tiers["triple_burden_mid"] / age_zip_risk_tiers["any_obesity_mid"].replace(0, np.nan)
    )
    age_zip_risk_tiers["age_sort"] = age_zip_risk_tiers["Age Band"].map(age_sort_key)
    age_zip_risk_tiers = age_zip_risk_tiers.sort_values(["ZIP Classification", "age_sort"]).drop(columns=["age_sort"])
    write_csv(age_zip_risk_tiers, "table_12_age_zip_classification_risk_tiers_2022_2024.csv")

    # BMI trend profiles.
    trend_age = trend_summary(trend_demo[trend_demo["dimension_type"].eq("Age Groups")], ["dimension_value"])
    trend_age["age_sort"] = trend_age["dimension_value"].map(age_sort_key)
    trend_age = trend_age.sort_values("age_sort").drop(columns=["age_sort"])
    trend_geo_demo = trend_summary(trend_demo[trend_demo["dimension_type"].eq("Geography Groups")], ["dimension_value"])
    trend_zip_class = trend_summary(trend_zip, ["zip_classification"]).sort_values("meaningful_bmi_increase_rate", ascending=False)
    trend_zip_summary = trend_summary(trend_zip, ["zip", "zip_classification"])
    trend_zip_summary = trend_zip_summary.rename(columns={"zip": "ZIP", "zip_classification": "ZIP Classification"})
    write_csv(trend_age, "table_04a_bmi_worsening_by_age.csv")
    write_csv(trend_geo_demo, "table_04b_bmi_worsening_by_geography_demo.csv")
    write_csv(trend_zip_class, "table_04c_bmi_worsening_by_zip_classification.csv")
    write_csv(trend_zip_summary, "table_04d_bmi_worsening_by_zip.csv")

    # ZIP-level older-adult hotspots.
    zip_60 = summarize_comorbidity(
        primary[primary["Age Band"].isin(AGE_60_PLUS)],
        ["ZIP", "ZIP Classification"],
        ["any_obesity", "obesity_complex", "triple_burden", "obesity_only"],
    )
    add_ratio(zip_60, "obesity_complex", "any_obesity", "obesity_complex_among_obese")
    add_ratio(zip_60, "triple_burden", "any_obesity", "triple_burden_among_obese")
    global_rate = zip_60["triple_burden_mid"].sum() / zip_60["total_mid"].sum()
    prior_n = 200.0
    zip_60["triple_burden_rate_shrunk"] = (zip_60["triple_burden_mid"] + global_rate * prior_n) / (zip_60["total_mid"] + prior_n)
    zip_60["annualized_triple_burden_mid"] = zip_60["triple_burden_mid"] / zip_60["years_observed"].replace(0, np.nan)
    zip_60["annualized_total_mid"] = zip_60["total_mid"] / zip_60["years_observed"].replace(0, np.nan)
    if not census.empty:
        zip_60 = zip_60.merge(census[["ZIP", "NAME", "acs_2022_total_population"]], on="ZIP", how="left")
        zip_60["annualized_wchq_triple_per_10k_zcta_pop"] = (
            zip_60["annualized_triple_burden_mid"] / zip_60["acs_2022_total_population"].replace(0, np.nan) * 10000
        )
        zip_60["wchq_age60plus_denominator_per_10k_zcta_pop"] = (
            (zip_60["total_mid"] / zip_60["years_observed"].replace(0, np.nan))
            / zip_60["acs_2022_total_population"].replace(0, np.nan)
            * 10000
        )
    else:
        zip_60["NAME"] = np.nan
        zip_60["acs_2022_total_population"] = np.nan
        zip_60["annualized_wchq_triple_per_10k_zcta_pop"] = np.nan
        zip_60["wchq_age60plus_denominator_per_10k_zcta_pop"] = np.nan

    if not sdoh.empty:
        sdoh_cols = [
            "ZIP",
            "poverty_rate",
            "median_household_income",
            "unemployment_rate",
            "less_than_high_school_rate",
            "acs_deprivation_proxy_z",
            "acs_deprivation_proxy_percentile",
            "acs_deprivation_proxy_quintile",
            "acs_deprivation_proxy_n_components",
        ]
        zip_60 = zip_60.merge(sdoh[sdoh_cols], on="ZIP", how="left")
    else:
        for col in [
            "poverty_rate",
            "median_household_income",
            "unemployment_rate",
            "less_than_high_school_rate",
            "acs_deprivation_proxy_z",
            "acs_deprivation_proxy_percentile",
            "acs_deprivation_proxy_quintile",
            "acs_deprivation_proxy_n_components",
        ]:
            zip_60[col] = np.nan

    zip_60_rankable = zip_60[zip_60["total_mid"].ge(250)].copy()
    hotspot_rate = zip_60_rankable.sort_values("triple_burden_rate_shrunk", ascending=False).head(50)
    hotspot_volume = zip_60.sort_values("triple_burden_mid", ascending=False).head(50)
    hotspot_density = zip_60_rankable.dropna(subset=["annualized_wchq_triple_per_10k_zcta_pop"]).sort_values(
        "annualized_wchq_triple_per_10k_zcta_pop", ascending=False
    ).head(50)
    zip_class_density_coverage = (
        zip_60.groupby("ZIP Classification", dropna=False)
        .agg(
            total_zip_count=("ZIP", "nunique"),
            zips_with_acs_pop=("acs_2022_total_population", lambda s: int(s.notna().sum())),
        )
        .reset_index()
    )
    zip_class_density_coverage["zips_without_acs_pop"] = (
        zip_class_density_coverage["total_zip_count"] - zip_class_density_coverage["zips_with_acs_pop"]
    )
    zip_class_density_coverage["acs_match_pct"] = (
        zip_class_density_coverage["zips_with_acs_pop"] / zip_class_density_coverage["total_zip_count"].replace(0, np.nan)
    )
    zip_class_density = (
        zip_60.dropna(subset=["acs_2022_total_population"])
        .groupby("ZIP Classification", dropna=False)
        .agg(
            acs_2022_total_population=("acs_2022_total_population", "sum"),
            annualized_triple_burden_mid=("annualized_triple_burden_mid", "sum"),
            annualized_wchq_age60plus_denominator=("annualized_total_mid", "sum"),
        )
        .reset_index()
    )
    zip_class_density = zip_class_density.merge(zip_class_density_coverage, on="ZIP Classification", how="outer")
    if not zip_class_density.empty:
        zip_class_density["annualized_wchq_triple_per_10k_zcta_pop"] = (
            zip_class_density["annualized_triple_burden_mid"]
            / zip_class_density["acs_2022_total_population"].replace(0, np.nan)
            * 10000
        )
        zip_class_density["wchq_age60plus_denominator_per_10k_zcta_pop"] = (
            zip_class_density["annualized_wchq_age60plus_denominator"]
            / zip_class_density["acs_2022_total_population"].replace(0, np.nan)
            * 10000
        )
        zip_class_density = zip_class_density.sort_values("annualized_wchq_triple_per_10k_zcta_pop", ascending=False)
    hotspot_rate["hotspot_type"] = "high_rate_shrunk_denominator_250plus"
    hotspot_volume["hotspot_type"] = "high_volume"
    hotspot_density["hotspot_type"] = "high_annualized_wchq_per_10k_zcta_pop"
    zip_hotspots = pd.concat([hotspot_rate, hotspot_volume, hotspot_density], ignore_index=True)
    write_csv(zip_60, "table_05_all_zip_age60plus_complexity_2022_2024.csv")
    write_csv(zip_hotspots, "table_05_zip_hotspots_60plus_2022_2024.csv")
    write_csv(hotspot_density, "table_05b_zip_community_burden_density_60plus.csv")
    write_csv(zip_class_density, "table_03c_zip_classification_burden_density_60plus.csv")

    # Silent-risk ZIPs: stable obesity prevalence, rising older-adult triple burden.
    zip_bmi = compute_zip_bmi(severity)
    b19 = zip_bmi[zip_bmi["year"].eq(2019)][["ZIP", "ZIP Classification", "bmi_denominator", "any_obesity_rate", "severe_obesity_rate"]].rename(
        columns={
            "bmi_denominator": "bmi_denominator_2019",
            "any_obesity_rate": "any_obesity_rate_2019",
            "severe_obesity_rate": "severe_obesity_rate_2019",
        }
    )
    b23 = zip_bmi[zip_bmi["year"].eq(2023)][["ZIP", "bmi_denominator", "any_obesity_rate", "severe_obesity_rate"]].rename(
        columns={
            "bmi_denominator": "bmi_denominator_2023",
            "any_obesity_rate": "any_obesity_rate_2023",
            "severe_obesity_rate": "severe_obesity_rate_2023",
        }
    )
    stable_bmi = b19.merge(b23, on="ZIP", how="inner")
    stable_bmi["any_obesity_rate_change_2019_2023"] = stable_bmi["any_obesity_rate_2023"] - stable_bmi["any_obesity_rate_2019"]
    stable_bmi["severe_obesity_rate_2023"] = stable_bmi["severe_obesity_rate_2023"]

    zip_year_60 = summarize_comorbidity(
        primary[primary["Age Band"].isin(AGE_60_PLUS)],
        ["ZIP", "Year"],
        ["triple_burden", "obesity_complex", "any_obesity"],
    )
    y22 = zip_year_60[zip_year_60["Year"].eq(2022)][["ZIP", "total_mid", "triple_burden_mid", "triple_burden_rate_mid", "obesity_complex_rate_mid"]].rename(
        columns={
            "total_mid": "age60_total_mid_2022",
            "triple_burden_mid": "triple_burden_mid_2022",
            "triple_burden_rate_mid": "triple_burden_rate_mid_2022",
            "obesity_complex_rate_mid": "obesity_complex_rate_mid_2022",
        }
    )
    y24 = zip_year_60[zip_year_60["Year"].eq(2024)][["ZIP", "total_mid", "triple_burden_mid", "triple_burden_rate_mid", "obesity_complex_rate_mid"]].rename(
        columns={
            "total_mid": "age60_total_mid_2024",
            "triple_burden_mid": "triple_burden_mid_2024",
            "triple_burden_rate_mid": "triple_burden_rate_mid_2024",
            "obesity_complex_rate_mid": "obesity_complex_rate_mid_2024",
        }
    )
    silent = stable_bmi.merge(y22, on="ZIP", how="inner").merge(y24, on="ZIP", how="inner")
    silent["triple_burden_rate_change_2022_2024"] = silent["triple_burden_rate_mid_2024"] - silent["triple_burden_rate_mid_2022"]
    silent["triple_burden_count_change_2022_2024"] = silent["triple_burden_mid_2024"] - silent["triple_burden_mid_2022"]
    silent["obesity_complex_rate_change_2022_2024"] = silent["obesity_complex_rate_mid_2024"] - silent["obesity_complex_rate_mid_2022"]
    silent_candidates = silent[
        silent["bmi_denominator_2019"].ge(100)
        & silent["bmi_denominator_2023"].ge(100)
        & silent["age60_total_mid_2022"].ge(100)
        & silent["age60_total_mid_2024"].ge(100)
        & silent["any_obesity_rate_change_2019_2023"].between(-0.01, 0.01)
        & silent["triple_burden_rate_change_2022_2024"].ge(0.005)
    ].copy()
    silent_candidates = silent_candidates.sort_values(["triple_burden_rate_change_2022_2024", "triple_burden_count_change_2022_2024"], ascending=False)
    write_csv(silent, "table_06_all_zip_silent_risk_inputs.csv")
    write_csv(silent_candidates, "table_06_silent_risk_zip_candidates.csv")

    # Convergent risk index: all-age severe obesity + all-age BMI worsening + older-adult triple burden.
    z23 = zip_bmi[zip_bmi["year"].eq(2023)][["ZIP", "bmi_denominator", "severe_obesity_rate", "any_obesity_rate"]]
    convergent = (
        zip_60[["ZIP", "ZIP Classification", "total_mid", "triple_burden_mid", "triple_burden_rate_mid", "triple_burden_rate_shrunk"]]
        .merge(z23, on="ZIP", how="inner")
        .merge(trend_zip_summary[["ZIP", "trend_denominator", "meaningful_bmi_increase_rate", "large_bmi_increase_rate"]], on="ZIP", how="inner")
    )
    convergent = convergent[
        convergent["total_mid"].ge(250)
        & convergent["bmi_denominator"].ge(250)
        & convergent["trend_denominator"].ge(100)
    ].copy()
    convergent["triple_rate_percentile"] = percentile_rank(convergent["triple_burden_rate_shrunk"])
    convergent["triple_volume_percentile"] = percentile_rank(convergent["triple_burden_mid"])
    convergent["severe_obesity_percentile"] = percentile_rank(convergent["severe_obesity_rate"])
    convergent["bmi_worsening_percentile"] = percentile_rank(convergent["meaningful_bmi_increase_rate"])
    convergent["convergent_risk_index"] = convergent[
        ["triple_rate_percentile", "triple_volume_percentile", "severe_obesity_percentile", "bmi_worsening_percentile"]
    ].mean(axis=1)
    convergent = convergent.sort_values("convergent_risk_index", ascending=False)
    write_csv(convergent, "table_07_convergent_risk_zips.csv")

    # Statistical tests and distribution summaries.
    age_for_tests = age_profile.copy()
    age_for_tests["score"] = range(1, len(age_for_tests) + 1)
    trend_triple = cochran_armitage_trend_test(
        age_for_tests["triple_burden_mid"], age_for_tests["total_mid"], age_for_tests["score"]
    )
    trend_complex = cochran_armitage_trend_test(
        age_for_tests["obesity_complex_mid"], age_for_tests["any_obesity_mid"], age_for_tests["score"]
    )
    trend_obesity = cochran_armitage_trend_test(
        age_for_tests["any_obesity_mid"], age_for_tests["total_mid"], age_for_tests["score"]
    )

    stats_records = [
        {
            "analysis": "Cochran-Armitage trend across age bands 50-54 to 80-85",
            "comparison": "Triple burden prevalence",
            "estimate": trend_triple["z"],
            "estimate_label": "z",
            "p_value": trend_triple["p_value"],
            "interpretation": "Tests monotonic age trend in obesity + diabetes + hypertension prevalence.",
        },
        {
            "analysis": "Cochran-Armitage trend across age bands 50-54 to 80-85",
            "comparison": "Obesity with diabetes and/or hypertension among patients with obesity",
            "estimate": trend_complex["z"],
            "estimate_label": "z",
            "p_value": trend_complex["p_value"],
            "interpretation": "Tests monotonic age trend in cardiometabolic complexity among patients with obesity.",
        },
        {
            "analysis": "Cochran-Armitage trend across age bands 50-54 to 80-85",
            "comparison": "Any obesity prevalence",
            "estimate": trend_obesity["z"],
            "estimate_label": "z",
            "p_value": trend_obesity["p_value"],
            "interpretation": "Tests monotonic age trend in any-obesity prevalence.",
        },
    ]

    zip_class_indexed = zip_class_60.set_index("ZIP Classification")
    comparison_specs = [
        ("Urban Underserved", "Urban Advantaged", "triple_burden", "total", "Triple burden prevalence"),
        ("Urban Underserved", "Urban Advantaged", "obesity_complex", "any_obesity", "Complexity among patients with obesity"),
        ("Rural Underserved", "Rural Advantaged", "triple_burden", "total", "Triple burden prevalence"),
        ("Rural Underserved", "Rural Advantaged", "obesity_complex", "any_obesity", "Complexity among patients with obesity"),
        ("Rural", "Urban", "triple_burden", "total", "Triple burden prevalence"),
    ]
    comparison_rows = []
    for group_a, group_b, numerator, denominator, outcome in comparison_specs:
        if group_a not in zip_class_indexed.index or group_b not in zip_class_indexed.index:
            continue
        row_a = zip_class_indexed.loc[group_a]
        row_b = zip_class_indexed.loc[group_b]
        n1 = row_a["total_mid"] if denominator == "total" else row_a[f"{denominator}_mid"]
        n2 = row_b["total_mid"] if denominator == "total" else row_b[f"{denominator}_mid"]
        test = two_proportion_test(row_a[f"{numerator}_mid"], n1, row_b[f"{numerator}_mid"], n2)
        comparison_rows.append(
            {
                "outcome": outcome,
                "group_a": group_a,
                "group_b": group_b,
                "group_a_rate": test["p1"],
                "group_b_rate": test["p2"],
                "absolute_difference": test["difference"],
                "risk_ratio": test["risk_ratio"],
                "z": test["z"],
                "p_value": test["p_value"],
            }
        )
        stats_records.append(
            {
                "analysis": "Two-proportion z-test by ZIP classification, age 60+",
                "comparison": f"{outcome}: {group_a} vs {group_b}",
                "estimate": test["risk_ratio"],
                "estimate_label": "risk ratio",
                "p_value": test["p_value"],
                "interpretation": f"{group_a} compared with {group_b}; absolute difference {test['difference'] * 100:.1f} percentage points.",
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)
    write_csv(comparison_df, "table_09a_zip_classification_statistical_comparisons.csv")

    dist_metrics = [
        distribution_summary(zip_60_rankable["total_mid"], "ZIP age 60+ WCHQ denominator, 2022-2024"),
        distribution_summary(zip_60_rankable["triple_burden_rate_mid"], "ZIP age 60+ triple-burden prevalence"),
        distribution_summary(zip_60_rankable["triple_burden_rate_shrunk"], "ZIP age 60+ shrunk triple-burden prevalence"),
        distribution_summary(zip_60_rankable["obesity_complex_among_obese_mid"], "ZIP age 60+ complexity among patients with obesity"),
        distribution_summary(zip_60_rankable["annualized_wchq_triple_per_10k_zcta_pop"], "Annualized WCHQ triple burden per 10k ZCTA residents"),
    ]
    distribution_df = pd.DataFrame(dist_metrics)
    write_csv(distribution_df, "table_09b_zip_distribution_statistics.csv")

    deprivation_zip = zip_60_rankable[
        zip_60_rankable["acs_deprivation_proxy_z"].notna()
        & zip_60_rankable["acs_deprivation_proxy_quintile"].notna()
    ].copy()
    if not deprivation_zip.empty:
        deprivation_zip["acs_deprivation_proxy_quintile"] = pd.Categorical(
            deprivation_zip["acs_deprivation_proxy_quintile"],
            categories=["Q1 least deprived", "Q2", "Q3", "Q4", "Q5 most deprived"],
            ordered=True,
        )
    write_csv(deprivation_zip, "table_10a_zip_acs_deprivation_proxy_analysis_dataset.csv")

    if not deprivation_zip.empty:
        deprivation_quintile = (
            deprivation_zip.groupby("acs_deprivation_proxy_quintile", observed=False)
            .agg(
                zip_count=("ZIP", "nunique"),
                total_mid=("total_mid", "sum"),
                triple_burden_mid=("triple_burden_mid", "sum"),
                any_obesity_mid=("any_obesity_mid", "sum"),
                obesity_complex_mid=("obesity_complex_mid", "sum"),
                median_deprivation_z=("acs_deprivation_proxy_z", "median"),
                median_poverty_rate=("poverty_rate", "median"),
                median_household_income=("median_household_income", "median"),
                median_annualized_triple_per_10k=("annualized_wchq_triple_per_10k_zcta_pop", "median"),
            )
            .reset_index()
        )
        deprivation_quintile["triple_burden_rate_mid"] = (
            deprivation_quintile["triple_burden_mid"] / deprivation_quintile["total_mid"].replace(0, np.nan)
        )
        deprivation_quintile["obesity_complex_among_obese_mid"] = (
            deprivation_quintile["obesity_complex_mid"] / deprivation_quintile["any_obesity_mid"].replace(0, np.nan)
        )
        q1 = deprivation_quintile[deprivation_quintile["acs_deprivation_proxy_quintile"].eq("Q1 least deprived")]
        q5 = deprivation_quintile[deprivation_quintile["acs_deprivation_proxy_quintile"].eq("Q5 most deprived")]
        if not q1.empty and not q5.empty:
            qtest = two_proportion_test(
                float(q5["triple_burden_mid"].iloc[0]),
                float(q5["total_mid"].iloc[0]),
                float(q1["triple_burden_mid"].iloc[0]),
                float(q1["total_mid"].iloc[0]),
            )
            stats_records.append(
                {
                    "analysis": "Two-proportion z-test by ACS deprivation proxy quintile",
                    "comparison": "Q5 most deprived vs Q1 least deprived, age 60+ triple-burden prevalence",
                    "estimate": qtest["risk_ratio"],
                    "estimate_label": "risk ratio",
                    "p_value": qtest["p_value"],
                    "interpretation": f"Q5 vs Q1 absolute difference {qtest['difference'] * 100:.1f} percentage points.",
                }
            )
        write_csv(deprivation_quintile, "table_10b_acs_deprivation_proxy_quintiles.csv")

        corr_specs = [
            ("ACS deprivation proxy z-score", "triple_burden_rate_shrunk", "Shrunk WCHQ triple-burden prevalence"),
            ("ACS deprivation proxy z-score", "annualized_wchq_triple_per_10k_zcta_pop", "Annualized WCHQ triple burden per 10k ZCTA residents"),
            ("Poverty rate", "triple_burden_rate_shrunk", "Shrunk WCHQ triple-burden prevalence"),
            ("Median household income", "triple_burden_rate_shrunk", "Shrunk WCHQ triple-burden prevalence"),
        ]
        corr_rows = []
        predictor_map = {
            "ACS deprivation proxy z-score": "acs_deprivation_proxy_z",
            "Poverty rate": "poverty_rate",
            "Median household income": "median_household_income",
        }
        for predictor_label, outcome_col, outcome_label in corr_specs:
            result = spearman_approx(deprivation_zip[predictor_map[predictor_label]], deprivation_zip[outcome_col])
            corr_rows.append(
                {
                    "predictor": predictor_label,
                    "outcome": outcome_label,
                    "n": result["n"],
                    "spearman_rho": result["rho"],
                    "p_value": result["p_value"],
                }
            )
            stats_records.append(
                {
                    "analysis": "Spearman rank correlation across ZIPs with age 60+ denominator >=250",
                    "comparison": f"{predictor_label} vs {outcome_label}",
                    "estimate": result["rho"],
                    "estimate_label": "Spearman rho",
                    "p_value": result["p_value"],
                    "interpretation": "ZIP-level ecological association; not patient-level inference.",
                }
            )
        deprivation_correlations = pd.DataFrame(corr_rows)
    else:
        deprivation_quintile = pd.DataFrame()
        deprivation_correlations = pd.DataFrame()
    deprivation_correlations_export = deprivation_correlations.copy()
    if not deprivation_correlations_export.empty:
        deprivation_correlations_export["p_value_display"] = deprivation_correlations_export["p_value"].map(format_p)
    write_csv(deprivation_correlations_export, "table_10c_acs_deprivation_proxy_correlations.csv")

    statistical_tests = pd.DataFrame(stats_records)
    statistical_tests_export = statistical_tests.copy()
    if not statistical_tests_export.empty:
        statistical_tests_export["p_value_display"] = statistical_tests_export["p_value"].map(format_p)
    write_csv(statistical_tests_export, "table_09_statistical_tests_summary.csv")

    # Population/source description summary for the first results table.
    bmi_all_2023 = severity[
        severity["source_sheet"].eq("BMI Over Time_Demographics")
        & severity["dimension_type"].eq("All WCHQ")
        & severity["dimension_value"].eq("All")
        & severity["year"].eq(2023)
    ].copy()
    bmi_2023_denominator = bmi_all_2023.loc[bmi_all_2023["bmi_range"].eq("Total Population"), "count"].sum()
    bmi_2023_class1 = bmi_all_2023.loc[bmi_all_2023["bmi_range"].eq("Class 1 Obesity (BMI 30-34.9)"), "count"].sum()
    bmi_2023_class2 = bmi_all_2023.loc[bmi_all_2023["bmi_range"].eq("Class 2 Obesity (BMI 35 - 39.9)"), "count"].sum()
    bmi_2023_class3 = bmi_all_2023.loc[bmi_all_2023["bmi_range"].eq("Class 3 Obesity (BMI 40+)"), "count"].sum()
    bmi_2023_any_obesity = bmi_2023_class1 + bmi_2023_class2 + bmi_2023_class3
    bmi_2023_severe_obesity = bmi_2023_class2 + bmi_2023_class3

    trend_total_summary = trend_summary(trend_demo[trend_demo["dimension_type"].eq("Total Population")], ["dimension_value"])
    trend_total_row = trend_total_summary.iloc[0]

    age50_denominator = age_profile["total_mid"].sum()
    age50_any_obesity = age_profile["any_obesity_mid"].sum()
    age50_obesity_complex = age_profile["obesity_complex_mid"].sum()
    age50_triple = age_profile["triple_burden_mid"].sum()

    age60_denominator = zip_class_60["total_mid"].sum()
    age60_any_obesity = zip_class_60["any_obesity_mid"].sum()
    age60_obesity_complex = zip_class_60["obesity_complex_mid"].sum()
    age60_triple = zip_class_60["triple_burden_mid"].sum()

    population_summary = pd.DataFrame(
        [
            {
                "Analytic population": "BMI severity extract, all WCHQ patients",
                "Years": "2023",
                "Unit": "Patient-year aggregate",
                "Denominator": f"{bmi_2023_denominator:,.0f}",
                "Geographic coverage": f"{severity.loc[severity['source_sheet'].eq('BMI Over Time_ZIP'), 'zip'].nunique():,} ZIPs; {severity.loc[severity['source_sheet'].eq('BMI Over Time_County'), 'county'].nunique():,} counties",
                "Key population profile": f"Any obesity {count_pct_text(bmi_2023_any_obesity, bmi_2023_denominator)}; severe obesity {count_pct_text(bmi_2023_severe_obesity, bmi_2023_denominator)}; Class 3 obesity {count_pct_text(bmi_2023_class3, bmi_2023_denominator)}",
            },
            {
                "Analytic population": "BMI trajectory extract, all WCHQ patients",
                "Years": "Trend extract",
                "Unit": "Patient-level BMI change category aggregate",
                "Denominator": f"{trend_total_row['trend_denominator']:,.0f}",
                "Geographic coverage": f"{trend_zip['zip'].nunique():,} ZIPs; {trend_county['county'].nunique():,} counties",
                "Key population profile": f"BMI increase >=3 units {count_pct_text(trend_total_row['meaningful_bmi_increase_count'], trend_total_row['trend_denominator'])}; BMI increase >=5 units {count_pct_text(trend_total_row['large_bmi_increase_count'], trend_total_row['trend_denominator'])}",
            },
            {
                "Analytic population": "Age 50-85 comorbidity cohort",
                "Years": "2022-2024",
                "Unit": "ZIP-age-year aggregate",
                "Denominator": f"{age50_denominator:,.0f}",
                "Geographic coverage": f"{primary['ZIP'].nunique():,} ZIPs",
                "Key population profile": f"Any obesity {count_pct_text(age50_any_obesity, age50_denominator)}; triple burden {count_pct_text(age50_triple, age50_denominator)}; obesity with DM/HTN among obese {pct(age50_obesity_complex / age50_any_obesity, 1)}",
            },
            {
                "Analytic population": "Age 60-85 comorbidity cohort",
                "Years": "2022-2024",
                "Unit": "ZIP-age-year aggregate",
                "Denominator": f"{age60_denominator:,.0f}",
                "Geographic coverage": f"{zip_60['ZIP'].nunique():,} ZIPs; {zip_60_rankable['ZIP'].nunique():,} ZIPs with denominator >=250",
                "Key population profile": f"Any obesity {count_pct_text(age60_any_obesity, age60_denominator)}; triple burden {count_pct_text(age60_triple, age60_denominator)}; obesity with DM/HTN among obese {pct(age60_obesity_complex / age60_any_obesity, 1)}",
            },
            {
                "Analytic population": "ACS-linked ZIP/ZCTA sensitivity set",
                "Years": "ACS 2022 + WCHQ 2022-2024",
                "Unit": "ZIP/ZCTA ecological aggregate",
                "Denominator": f"{deprivation_zip['ZIP'].nunique() if not deprivation_zip.empty else 0:,} ZIPs",
                "Geographic coverage": f"{quality['census_zcta_rows']:,} national ZCTAs cached; {zip_60_rankable['acs_2022_total_population'].notna().sum():,} rankable WCHQ ZIPs matched to ACS population",
                "Key population profile": "Used for community burden density and ACS deprivation proxy; not patient-level ADI or true population prevalence",
            },
        ]
    )
    write_csv(population_summary, "table_00_population_description_summary.csv")

    # Research-question output map.
    rq = pd.DataFrame(
        [
            ["Phenotype shift with age", "Answerable", "table_01_age_phenotype_shift_2022_2024.csv"],
            ["Severe obesity concentration by age", "Answerable", "table_02_bmi_severity_by_age_2019_2023.csv"],
            ["Rural/urban and underserved differences", "Answerable for multimorbidity; partial for age-specific severity", "table_03_zip_classification_age60plus_2022_2024.csv"],
            ["BMI worsening by age/geography", "Partially answerable; age and geography separate", "table_04a_bmi_worsening_by_age.csv; table_04c_bmi_worsening_by_zip_classification.csv"],
            ["ZIP hotspots", "Answerable with denominator/shrinkage rules", "table_05_zip_hotspots_60plus_2022_2024.csv"],
            ["Silent-risk ZIPs", "Partially answerable; time windows differ", "table_06_silent_risk_zip_candidates.csv"],
            ["Convergent ZIP risk index", "Partially answerable; ecological/prioritization index", "table_07_convergent_risk_zips.csv"],
            ["Food insecurity/SDOH", "Partially answerable with ACS ZCTA deprivation proxy; no food insecurity variable", "table_10b_acs_deprivation_proxy_quintiles.csv; table_10c_acs_deprivation_proxy_correlations.csv"],
            ["Condition coupling by age", "Answerable descriptively for obesity, diabetes, and hypertension; not causal or longitudinal", "table_11_condition_coupling_by_age_2022_2024.csv"],
            ["Age-geography lower/moderate/highest risk tiers", "Answerable descriptively by age band and ZIP classification", "table_12_age_zip_classification_risk_tiers_2022_2024.csv"],
            ["Mean age/mean BMI by ZIP", "Not answerable without patient-level data", "Not generated"],
        ],
        columns=["question_theme", "answerability", "result_file"],
    )
    write_csv(rq, "table_08_research_question_answerability_after_analysis.csv")

    # Figures.
    fig_dir = OUT / "figures"
    save_svg_multi_line(
        fig_dir / "fig_01_age_phenotype_shift.svg",
        "Age gradient: obesity prevalence vs complexity among obesity patients",
        age_profile["Age Band"].tolist(),
        {
            "Any obesity prevalence": age_profile["any_obesity_rate_mid"].tolist(),
            "Complexity among obese": age_profile["obesity_complex_among_obese_mid"].tolist(),
            "Triple burden among obese": age_profile["triple_burden_among_obese_mid"].tolist(),
        },
    )
    severe_2023 = bmi_age[bmi_age["year"].eq(2023)].copy()
    save_svg_bar(
        fig_dir / "fig_02_severe_obesity_by_age_2023.svg",
        "Severe obesity by age group, 2023",
        severe_2023["age_group"].tolist(),
        severe_2023["severe_obesity_rate"].tolist(),
    )
    save_svg_bar(
        fig_dir / "fig_03_triple_burden_by_zip_class_age60plus.svg",
        "Age 60+ triple burden by ZIP classification, 2022-2024",
        zip_class_60["ZIP Classification"].tolist(),
        zip_class_60["triple_burden_rate_mid"].tolist(),
    )
    save_svg_scatter(
        fig_dir / "fig_04_convergent_risk_scatter.svg",
        "ZIP-level severe obesity vs older-adult triple burden",
        convergent.head(250),
        "severe_obesity_rate",
        "triple_burden_rate_shrunk",
        "ZIP",
    )

    # Data-quality audit markdown.
    census_note = (
        "- ACS 2022 ZCTA total population was fetched and is used only for annualized WCHQ burden density per 10,000 residents, not as true population prevalence."
        if quality["census_zcta_rows"] > 0
        else "- ACS/ZCTA population density was not populated in this run because the Census API returned a missing-key response. WCHQ-internal ZIP rates and volumes remain complete."
    )

    quality_md = f"""# WCHQ Obesity Analysis Data Quality Audit

Generated: 2026-05-18

## Source Coverage

| Item | Value |
|---|---:|
| BMI severity long rows | {quality['bmi_severity_rows_long']:,} |
| BMI trend demographic long rows | {quality['trend_demo_rows_long']:,} |
| BMI trend county long rows | {quality['trend_county_rows_long']:,} |
| BMI trend ZIP long rows | {quality['trend_zip_rows_long']:,} |
| Comorbidity rows | {quality['comorbidity_rows']:,} |
| Comorbidity unique ZIPs | {quality['comorbidity_unique_zips']:,} |
| ZIPs mapped to WCHQ ZIP classification | {quality['comorbidity_mapped_zips']:,} |
| ZIPs unmapped to WCHQ ZIP classification | {quality['comorbidity_unmapped_zips']:,} |
| Suppressed total cells in comorbidity file | {quality['total_suppressed_cells']:,} |
| Suppressed condition-category cells in comorbidity file | {quality['condition_suppressed_cells']:,} |
| ACS 2022 ZCTA population rows fetched | {quality['census_zcta_rows']:,} |
| ACS 2022 ZCTA SDOH/deprivation rows fetched | {quality['acs_sdoh_zcta_rows']:,} |

## Analysis Decisions

- Primary comorbidity years: 2022-2024. 2025 is excluded from primary trend summaries because the row count is lower and may represent an incomplete year.
- Suppressed cells marked `>10` are treated as privacy-suppressed low-count cells. Aggregate outputs carry lower, midpoint, and upper estimates. The midpoint uses residual allocation within rows when row totals are known.
- ZIP hotspot rankings use denominator filtering and empirical-Bayes-style shrinkage for triple-burden rates.
{census_note}
- Official Neighborhood Atlas ADI is not applied to 5-digit ZIP/ZCTA results because the ADI is validated for census block group geography and the Neighborhood Atlas does not provide a 5-digit ZIP/ZCTA ADI dataset. An ACS ZCTA deprivation proxy is provided as a sensitivity/ecological SDOH analysis.
"""
    (OUT / "data_quality_audit.md").write_text(quality_md)

    # Scientific results report.
    age_summary = age_profile[
        [
            "Age Band",
            "total_mid",
            "any_obesity_rate_mid",
            "obesity_only_among_obese_mid",
            "obesity_complex_among_obese_mid",
            "triple_burden_among_obese_mid",
            "triple_burden_rate_mid",
        ]
    ].copy()
    for col in [
        "any_obesity_rate_mid",
        "obesity_only_among_obese_mid",
        "obesity_complex_among_obese_mid",
        "triple_burden_among_obese_mid",
        "triple_burden_rate_mid",
    ]:
        age_summary[col] = age_summary[col].map(lambda x: pct(x, 1))
    age_summary["total_mid"] = age_summary["total_mid"].map(lambda x: f"{x:,.0f}")
    age_summary = age_summary.rename(
        columns={
            "total_mid": "WCHQ denominator",
            "any_obesity_rate_mid": "Any obesity",
            "obesity_only_among_obese_mid": "Obesity only among obese",
            "obesity_complex_among_obese_mid": "Obesity + DM/HTN among obese",
            "triple_burden_among_obese_mid": "Triple burden among obese",
            "triple_burden_rate_mid": "Triple burden prevalence",
        }
    )

    zip_class_summary = zip_class_60[
        ["ZIP Classification", "total_mid", "any_obesity_rate_mid", "triple_burden_rate_mid", "obesity_complex_among_obese_mid"]
    ].copy()
    for col in ["any_obesity_rate_mid", "triple_burden_rate_mid", "obesity_complex_among_obese_mid"]:
        zip_class_summary[col] = zip_class_summary[col].map(lambda x: pct(x, 1))
    zip_class_summary["total_mid"] = zip_class_summary["total_mid"].map(lambda x: f"{x:,.0f}")
    zip_class_summary = zip_class_summary.rename(
        columns={
            "total_mid": "Age 60+ WCHQ denominator",
            "any_obesity_rate_mid": "Any obesity",
            "triple_burden_rate_mid": "Triple burden prevalence",
            "obesity_complex_among_obese_mid": "Obesity + DM/HTN among obese",
        }
    )

    trend_age_summary = trend_age[["dimension_value", "meaningful_bmi_increase_rate", "large_bmi_increase_rate"]].copy()
    for col in ["meaningful_bmi_increase_rate", "large_bmi_increase_rate"]:
        trend_age_summary[col] = trend_age_summary[col].map(lambda x: pct(x, 1))
    trend_age_summary = trend_age_summary.rename(
        columns={
            "dimension_value": "Age group",
            "meaningful_bmi_increase_rate": "BMI increase 3+",
            "large_bmi_increase_rate": "BMI increase 5+",
        }
    )

    top_convergent = convergent[
        [
            "ZIP",
            "ZIP Classification",
            "convergent_risk_index",
            "triple_burden_rate_shrunk",
            "severe_obesity_rate",
            "meaningful_bmi_increase_rate",
            "triple_burden_mid",
            "total_mid",
        ]
    ].head(15).copy()
    top_convergent["convergent_risk_index"] = top_convergent["convergent_risk_index"].map(lambda x: f"{x:.3f}")
    for col in ["triple_burden_rate_shrunk", "severe_obesity_rate", "meaningful_bmi_increase_rate"]:
        top_convergent[col] = top_convergent[col].map(lambda x: pct(x, 1))
    for col in ["triple_burden_mid", "total_mid"]:
        top_convergent[col] = top_convergent[col].map(lambda x: f"{x:,.0f}")
    top_convergent = top_convergent.rename(
        columns={
            "convergent_risk_index": "Index",
            "triple_burden_rate_shrunk": "Shrunk triple-burden rate",
            "severe_obesity_rate": "Severe obesity",
            "meaningful_bmi_increase_rate": "BMI increase 3+",
            "triple_burden_mid": "Triple-burden count",
            "total_mid": "Age 60+ denominator",
        }
    )

    if quality["census_zcta_rows"] > 0:
        density_class_summary = zip_class_density[
            [
                "ZIP Classification",
                "total_zip_count",
                "zips_with_acs_pop",
                "acs_match_pct",
                "acs_2022_total_population",
                "annualized_triple_burden_mid",
                "annualized_wchq_triple_per_10k_zcta_pop",
                "wchq_age60plus_denominator_per_10k_zcta_pop",
            ]
        ].copy()
        density_class_summary["acs_match_pct"] = density_class_summary["acs_match_pct"].map(lambda x: pct(x, 1))
        density_class_summary["acs_2022_total_population"] = density_class_summary["acs_2022_total_population"].map(
            lambda x: "" if pd.isna(x) else f"{x:,.0f}"
        )
        density_class_summary["annualized_triple_burden_mid"] = density_class_summary["annualized_triple_burden_mid"].map(
            lambda x: "" if pd.isna(x) else f"{x:,.1f}"
        )
        density_class_summary["annualized_wchq_triple_per_10k_zcta_pop"] = density_class_summary[
            "annualized_wchq_triple_per_10k_zcta_pop"
        ].map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
        density_class_summary["wchq_age60plus_denominator_per_10k_zcta_pop"] = density_class_summary[
            "wchq_age60plus_denominator_per_10k_zcta_pop"
        ].map(lambda x: "" if pd.isna(x) else f"{x:.1f}")
        density_class_summary = density_class_summary.rename(
            columns={
                "total_zip_count": "Total ZIPs",
                "zips_with_acs_pop": "ZIPs with ACS population",
                "acs_match_pct": "ACS ZIP match",
                "acs_2022_total_population": "ACS 2022 population",
                "annualized_triple_burden_mid": "Annualized WCHQ triple-burden count",
                "annualized_wchq_triple_per_10k_zcta_pop": "Annualized WCHQ triple burden per 10k residents",
                "wchq_age60plus_denominator_per_10k_zcta_pop": "Annualized WCHQ age 60+ denominator per 10k residents",
            }
        )

        top_density_summary = hotspot_density[
            [
                "ZIP",
                "ZIP Classification",
                "NAME",
                "annualized_triple_burden_mid",
                "acs_2022_total_population",
                "annualized_wchq_triple_per_10k_zcta_pop",
                "triple_burden_rate_shrunk",
            ]
        ].head(15).copy()
        top_density_summary["annualized_triple_burden_mid"] = top_density_summary["annualized_triple_burden_mid"].map(lambda x: f"{x:,.1f}")
        top_density_summary["acs_2022_total_population"] = top_density_summary["acs_2022_total_population"].map(lambda x: f"{x:,.0f}")
        top_density_summary["annualized_wchq_triple_per_10k_zcta_pop"] = top_density_summary[
            "annualized_wchq_triple_per_10k_zcta_pop"
        ].map(lambda x: f"{x:.1f}")
        top_density_summary["triple_burden_rate_shrunk"] = top_density_summary["triple_burden_rate_shrunk"].map(lambda x: pct(x, 1))
        top_density_summary = top_density_summary.rename(
            columns={
                "NAME": "ZCTA",
                "annualized_triple_burden_mid": "Annualized WCHQ triple-burden count",
                "acs_2022_total_population": "ACS 2022 population",
                "annualized_wchq_triple_per_10k_zcta_pop": "Annualized WCHQ triple burden per 10k residents",
                "triple_burden_rate_shrunk": "Shrunk WCHQ triple-burden rate",
            }
        )
        density_headline = (
            "6. **Census denominators add a community-burden view.** Annualized WCHQ triple-burden counts per 10,000 ZCTA residents were added as a density measure, separate from WCHQ-internal prevalence."
        )
        density_section = f"""
## Table 10. Census-Denominated Community Burden Density by ZIP Classification

ACS 2022 ZCTA population denominators allow a secondary burden-density view: annualized WCHQ age 60+ triple-burden patients per 10,000 ZCTA residents. This is **not disease prevalence** because WCHQ is a health-system observed denominator, but it helps identify places where the absolute WCHQ-observed burden is large relative to local population size. ZIP classification density should be read with the ACS match column; categories with sparse ZCTA matching, especially `Unclassified ZIP`, are less stable.

{markdown_table(density_class_summary)}

Interpretation: This table should be read as a burden-density screen, not disease prevalence. Among ZIP classifications with complete ACS matching, Rural Advantaged ZIPs had the highest annualized WCHQ age 60+ triple-burden density ({density_class_summary.loc[density_class_summary['ZIP Classification'].eq('Rural Advantaged'), 'Annualized WCHQ triple burden per 10k residents'].iloc[0]} per 10,000 residents), followed by Urban ({density_class_summary.loc[density_class_summary['ZIP Classification'].eq('Urban'), 'Annualized WCHQ triple burden per 10k residents'].iloc[0]}) and Rural ({density_class_summary.loc[density_class_summary['ZIP Classification'].eq('Rural'), 'Annualized WCHQ triple burden per 10k residents'].iloc[0]}). The Unclassified ZIP row is numerically high but has only {density_class_summary.loc[density_class_summary['ZIP Classification'].eq('Unclassified ZIP'), 'ACS ZIP match'].iloc[0]} ACS matching, so it should be treated as unstable.

## Table 11. Top ZIPs by Community Burden Density

Top ZIP density results require an age 60+ WCHQ denominator of at least 250 across 2022-2024 and an available ACS 2022 ZCTA population denominator.

{markdown_table(top_density_summary)}

Interpretation: The top-density table identifies small-population ZCTAs where WCHQ-observed triple burden is large relative to resident population. ZIP {top_density_summary.iloc[0]['ZIP']} had {top_density_summary.iloc[0]['Annualized WCHQ triple burden per 10k residents']} annualized WCHQ triple-burden patients per 10,000 ZCTA residents, with an annualized WCHQ count of {top_density_summary.iloc[0]['Annualized WCHQ triple-burden count']} and ACS population {top_density_summary.iloc[0]['ACS 2022 population']}. These ZIPs are useful for local planning hypotheses, but the denominator is geographic population while the numerator is WCHQ-observed patients.
"""
        census_limitation = "- ACS 2022 ZCTA population denominators are used only for community burden density per 10,000 residents, not true disease prevalence."
    else:
        density_headline = (
            "6. **Census denominator analysis was not populated.** The Census API did not return ZCTA population data in this run."
        )
        density_section = ""
        census_limitation = "- ACS ZCTA population denominators were not populated in this run because the Census API returned a missing-key response. If a Census API key is available, this can be added as a secondary community-burden-density analysis rather than true disease prevalence."

    statistical_summary = statistical_tests.copy()
    if not statistical_summary.empty:
        statistical_summary["estimate"] = statistical_summary.apply(
            lambda r: f"{r['estimate']:.2f}" if r["estimate_label"] == "z" else f"{r['estimate']:.2f}",
            axis=1,
        )
        statistical_summary["p_value"] = statistical_summary["p_value"].map(format_p)
        statistical_summary = statistical_summary.rename(
            columns={
                "analysis": "Analysis",
                "comparison": "Comparison",
                "estimate": "Estimate",
                "estimate_label": "Estimate type",
                "p_value": "P value",
                "interpretation": "Interpretation",
            }
        )
        statistical_summary = statistical_summary[
            ["Analysis", "Comparison", "Estimate type", "Estimate", "P value", "Interpretation"]
        ]

    comparison_summary = comparison_df.copy()
    if not comparison_summary.empty:
        for col in ["group_a_rate", "group_b_rate", "absolute_difference"]:
            comparison_summary[col] = comparison_summary[col].map(lambda x: f"{x * 100:.1f} pp" if col == "absolute_difference" else pct(x, 1))
        comparison_summary["risk_ratio"] = comparison_summary["risk_ratio"].map(lambda x: f"{x:.2f}")
        comparison_summary["p_value"] = comparison_summary["p_value"].map(format_p)
        comparison_summary = comparison_summary.rename(
            columns={
                "outcome": "Outcome",
                "group_a": "Group A",
                "group_b": "Group B",
                "group_a_rate": "Group A rate",
                "group_b_rate": "Group B rate",
                "absolute_difference": "Difference",
                "risk_ratio": "Risk ratio",
                "p_value": "P value",
            }
        )
        comparison_summary = comparison_summary[
            ["Outcome", "Group A", "Group A rate", "Group B", "Group B rate", "Difference", "Risk ratio", "P value"]
        ]

    distribution_report = distribution_df.copy()
    if not distribution_report.empty:
        def format_distribution_value(metric: str, value: float) -> str:
            if value is None or pd.isna(value):
                return ""
            metric_lower = str(metric).lower()
            if "prevalence" in metric_lower or "complexity" in metric_lower:
                return pct(value, 1)
            if "per 10k" in metric_lower:
                return f"{value:.1f}"
            return f"{value:,.1f}"

        for col in ["mean", "sd", "min", "p25", "median", "p75", "p90", "max"]:
            distribution_report[col] = distribution_report.apply(
                lambda row: format_distribution_value(row["metric"], row[col]),
                axis=1,
            )
        distribution_report = distribution_report.rename(
            columns={
                "metric": "Metric",
                "n": "N",
                "mean": "Mean",
                "sd": "SD",
                "min": "Min",
                "p25": "P25",
                "median": "Median",
                "p75": "P75",
                "p90": "P90",
                "max": "Max",
            }
        )

    if not deprivation_quintile.empty:
        deprivation_quintile_report = deprivation_quintile.copy()
        for col in ["triple_burden_rate_mid", "obesity_complex_among_obese_mid", "median_poverty_rate"]:
            deprivation_quintile_report[col] = deprivation_quintile_report[col].map(lambda x: pct(x, 1))
        deprivation_quintile_report["median_household_income"] = deprivation_quintile_report["median_household_income"].map(lambda x: f"${x:,.0f}")
        deprivation_quintile_report["median_annualized_triple_per_10k"] = deprivation_quintile_report[
            "median_annualized_triple_per_10k"
        ].map(lambda x: f"{x:.1f}")
        deprivation_quintile_report["total_mid"] = deprivation_quintile_report["total_mid"].map(lambda x: f"{x:,.0f}")
        deprivation_quintile_report["triple_burden_mid"] = deprivation_quintile_report["triple_burden_mid"].map(lambda x: f"{x:,.0f}")
        deprivation_quintile_report = deprivation_quintile_report.rename(
            columns={
                "acs_deprivation_proxy_quintile": "ACS deprivation proxy quintile",
                "zip_count": "ZIPs",
                "total_mid": "Age 60+ WCHQ denominator",
                "triple_burden_mid": "Triple-burden count",
                "median_deprivation_z": "Median deprivation z",
                "median_poverty_rate": "Median poverty",
                "median_household_income": "Median household income",
                "median_annualized_triple_per_10k": "Median annualized WCHQ triple burden per 10k",
                "triple_burden_rate_mid": "Triple burden prevalence",
                "obesity_complex_among_obese_mid": "Complexity among obese",
            }
        )
        deprivation_quintile_report = deprivation_quintile_report[
            [
                "ACS deprivation proxy quintile",
                "ZIPs",
                "Age 60+ WCHQ denominator",
                "Triple-burden count",
                "Triple burden prevalence",
                "Complexity among obese",
                "Median poverty",
                "Median household income",
                "Median annualized WCHQ triple burden per 10k",
            ]
        ]
    else:
        deprivation_quintile_report = pd.DataFrame()

    if not deprivation_correlations.empty:
        deprivation_correlation_report = deprivation_correlations.copy()
        deprivation_correlation_report["spearman_rho"] = deprivation_correlation_report["spearman_rho"].map(lambda x: f"{x:.3f}")
        deprivation_correlation_report["p_value"] = deprivation_correlation_report["p_value"].map(format_p)
        deprivation_correlation_report = deprivation_correlation_report.rename(
            columns={
                "predictor": "Predictor",
                "outcome": "Outcome",
                "n": "N",
                "spearman_rho": "Spearman rho",
                "p_value": "P value",
            }
        )
    else:
        deprivation_correlation_report = pd.DataFrame()

    population_report = population_summary.copy()

    bmi_severity_2023_report = severe_2023[
        ["age_group", "denominator", "any_obesity_rate", "severe_obesity_rate", "class3_rate"]
    ].copy()
    bmi_severity_2023_report["denominator"] = bmi_severity_2023_report["denominator"].map(lambda x: f"{x:,.0f}")
    for col in ["any_obesity_rate", "severe_obesity_rate", "class3_rate"]:
        bmi_severity_2023_report[col] = bmi_severity_2023_report[col].map(lambda x: pct(x, 1))
    bmi_severity_2023_report = bmi_severity_2023_report.rename(
        columns={
            "age_group": "Age group",
            "denominator": "2023 WCHQ denominator",
            "any_obesity_rate": "Any obesity",
            "severe_obesity_rate": "Severe obesity",
            "class3_rate": "Class 3 obesity",
        }
    )

    first_age = age_profile.iloc[0]
    peak_triple_age = age_profile.loc[age_profile["triple_burden_rate_mid"].idxmax()]
    oldest_age = age_profile.iloc[-1]
    peak_severe = severe_2023.loc[severe_2023["severe_obesity_rate"].idxmax()]
    oldest_bmi_age = severe_2023[severe_2023["age_group"].eq("80+")].iloc[0]
    age60_row = age_profile[age_profile["Age Band"].eq("60-64")].iloc[0]
    age75_row = age_profile[age_profile["Age Band"].eq("75-79")].iloc[0]
    silent_n = len(silent_candidates)
    trend_complex_p = statistical_tests.loc[
        statistical_tests["comparison"].eq("Obesity with diabetes and/or hypertension among patients with obesity"),
        "p_value",
    ].iloc[0]
    trend_obesity_p = statistical_tests.loc[
        statistical_tests["comparison"].eq("Any obesity prevalence"),
        "p_value",
    ].iloc[0]
    urban_cmp = comparison_df[
        comparison_df["outcome"].eq("Triple burden prevalence")
        & comparison_df["group_a"].eq("Urban Underserved")
        & comparison_df["group_b"].eq("Urban Advantaged")
    ]
    dep_rr = np.nan
    if not deprivation_quintile.empty:
        q1_report = deprivation_quintile[deprivation_quintile["acs_deprivation_proxy_quintile"].eq("Q1 least deprived")]
        q5_report = deprivation_quintile[deprivation_quintile["acs_deprivation_proxy_quintile"].eq("Q5 most deprived")]
        if not q1_report.empty and not q5_report.empty:
            dep_rr = (
                (q5_report["triple_burden_mid"].iloc[0] / q5_report["total_mid"].iloc[0])
                / (q1_report["triple_burden_mid"].iloc[0] / q1_report["total_mid"].iloc[0])
            )
            deprivation_headline = (
                f"7. **An ACS deprivation proxy showed a social-gradient signal.** ZIPs in the most deprived quintile had "
                f"{pct(q5_report['triple_burden_rate_mid'].iloc[0], 1)} age 60+ triple-burden prevalence versus "
                f"{pct(q1_report['triple_burden_rate_mid'].iloc[0], 1)} in the least deprived quintile "
                f"(risk ratio {dep_rr:.2f})."
            )
        else:
            deprivation_headline = "7. **An ACS deprivation proxy was added for ecological SDOH sensitivity analysis.**"
    else:
        deprivation_headline = "7. **ACS deprivation proxy analysis was not populated.**"

    report = f"""# Scientific Results: WCHQ Obesity, Aging, and Cardiometabolic Complexity

Generated: 2026-05-18

## Main Scientific Takeaway

The publishable story is a phenotype-shift story: in the WCHQ aggregate data, obesity in later adulthood is not just a higher-BMI state. Across older age bands, the share of patients with obesity who also have diabetes and/or hypertension rises, while severe obesity and rapid BMI gain are more concentrated before the oldest age bands. This creates a clinically interesting mismatch: the highest BMI severity and BMI gain signals occur earlier, while cardiometabolic complexity remains highly concentrated in older adults.

## Headline Findings

1. **Obesity becomes more complex with age.** In age {first_age['Age Band']}, {pct(first_age['obesity_complex_among_obese_mid'], 1)} of patients with obesity had diabetes and/or hypertension. By age {oldest_age['Age Band']}, this was {pct(oldest_age['obesity_complex_among_obese_mid'], 1)}.
2. **Triple burden peaks in late older age by prevalence.** The highest WCHQ triple-burden prevalence in 2022-2024 was age {peak_triple_age['Age Band']} at {pct(peak_triple_age['triple_burden_rate_mid'], 1)}.
3. **Severe obesity is concentrated before the oldest ages.** In 2023, the highest age-specific severe obesity prevalence was age {peak_severe['age_group']} at {pct(peak_severe['severe_obesity_rate'], 1)}.
4. **ZIP classification matters.** Age 60+ triple-burden prevalence varies substantially across ZIP classifications, especially between underserved and advantaged categories.
5. **Obesity prevalence alone can miss risk.** The silent-risk screen identified {silent_n:,} ZIP candidates where all-age obesity prevalence was approximately stable from 2019-2023 but age 60+ triple-burden prevalence rose from 2022-2024.
{density_headline}
{deprivation_headline}

## Table 1. Population Description Summary

{markdown_table(population_report)}

Interpretation: Table 1 shows that the BMI severity extract is broad and contemporary, with {bmi_2023_denominator:,.0f} WCHQ patients in 2023 and {count_pct_text(bmi_2023_any_obesity, bmi_2023_denominator)} having obesity. The BMI trajectory extract is smaller ({trend_total_row['trend_denominator']:,.0f} patients) and captures change categories, with {count_pct_text(trend_total_row['meaningful_bmi_increase_count'], trend_total_row['trend_denominator'])} gaining at least 3 BMI units. The comorbidity extract is the core older-adult analysis cohort: among age 50-85 patients from 2022-2024, {count_pct_text(age50_any_obesity, age50_denominator)} had obesity and {count_pct_text(age50_triple, age50_denominator)} had obesity plus diabetes plus hypertension. The age 60-85 cohort keeps the analysis focused on later-life clinical complexity, with {count_pct_text(age60_triple, age60_denominator)} in the highest-risk triple-burden category.

## Results Narrative

The overall pattern is a phenotype shift rather than a simple obesity-prevalence story. Across the age 50-85 comorbidity cohort, any-obesity prevalence declined from {pct(first_age['any_obesity_rate_mid'], 1)} at age {first_age['Age Band']} to {pct(oldest_age['any_obesity_rate_mid'], 1)} at age {oldest_age['Age Band']}. At the same time, cardiometabolic complexity among patients with obesity increased from {pct(first_age['obesity_complex_among_obese_mid'], 1)} to {pct(oldest_age['obesity_complex_among_obese_mid'], 1)}. The BMI severity and trajectory extracts point earlier in the life course: severe obesity peaked at age {peak_severe['age_group']} in 2023 ({pct(peak_severe['severe_obesity_rate'], 1)}), and BMI increase of at least 3 units was most common at age 18-29 ({pct(trend_age.loc[trend_age['dimension_value'].eq('18-29'), 'meaningful_bmi_increase_rate'].iloc[0], 1)}). Thus, the manuscript story is that BMI severity and BMI acceleration are earlier-life signals, while later-life obesity is increasingly a multimorbidity state.

## Table 2. Age Phenotype Shift, 2022-2024

{markdown_table(age_summary)}

Interpretation: Table 2 shows the central age-gradient result. Any-obesity prevalence decreased stepwise from {pct(first_age['any_obesity_rate_mid'], 1)} at age {first_age['Age Band']} to {pct(oldest_age['any_obesity_rate_mid'], 1)} at age {oldest_age['Age Band']}. In the opposite direction, obesity with diabetes and/or hypertension among obese patients increased from {pct(first_age['obesity_complex_among_obese_mid'], 1)} to {pct(oldest_age['obesity_complex_among_obese_mid'], 1)}. Triple-burden prevalence was highest at age {peak_triple_age['Age Band']} ({pct(peak_triple_age['triple_burden_rate_mid'], 1)}) and remained similarly high at age {age75_row['Age Band']} ({pct(age75_row['triple_burden_rate_mid'], 1)}). The insight is that obesity becomes less common in the oldest observed group, but obesity among those older patients is much less often isolated.

## Table 3. BMI Severity by Age, 2023

{markdown_table(bmi_severity_2023_report)}

Interpretation: Table 3 shows that severe obesity is concentrated before the oldest ages. Severe obesity was highest at age {peak_severe['age_group']} ({pct(peak_severe['severe_obesity_rate'], 1)}) and lower by age 80+ ({pct(oldest_bmi_age['severe_obesity_rate'], 1)}). Class 3 obesity followed the same broad pattern, with age {peak_severe['age_group']} showing {pct(peak_severe['class3_rate'], 1)} Class 3 obesity compared with {pct(oldest_bmi_age['class3_rate'], 1)} at age 80+. This supports the interpretation that the oldest adult comorbidity burden is not simply explained by the highest BMI-severity prevalence in old age.

Figure: `analysis_outputs/figures/fig_02_severe_obesity_by_age_2023.svg`

## Table 4. BMI Worsening by Age

{markdown_table(trend_age_summary)}

Interpretation: Table 4 reinforces the earlier-life signal. BMI increase of at least 3 units was {pct(trend_age.loc[trend_age['dimension_value'].eq('18-29'), 'meaningful_bmi_increase_rate'].iloc[0], 1)} at age 18-29, {pct(trend_age.loc[trend_age['dimension_value'].eq('40-49'), 'meaningful_bmi_increase_rate'].iloc[0], 1)} at age 40-49, and only {pct(trend_age.loc[trend_age['dimension_value'].eq('80+'), 'meaningful_bmi_increase_rate'].iloc[0], 1)} at age 80+. BMI increase of at least 5 units was uncommon overall but still showed the same direction, from {pct(trend_age.loc[trend_age['dimension_value'].eq('18-29'), 'large_bmi_increase_rate'].iloc[0], 1)} at age 18-29 to {pct(trend_age.loc[trend_age['dimension_value'].eq('80+'), 'large_bmi_increase_rate'].iloc[0], 1)} at age 80+. This table helps separate weight-gain dynamics from later-life multimorbidity concentration.

## Table 5. Statistical Evidence for the Main Patterns

{markdown_table(statistical_summary)}

Interpretation: Table 5 provides statistical support for the descriptive story. The age trend for any-obesity prevalence was strongly negative (z={trend_obesity['z']:.2f}, p{format_p_text(trend_obesity['p_value'])}), whereas the age trend for obesity with diabetes and/or hypertension among obese patients was strongly positive (z={trend_complex['z']:.2f}, p{format_p_text(trend_complex['p_value'])}). ZIP and ACS comparisons were also statistically significant where absolute differences were meaningful, including Urban Underserved versus Urban Advantaged triple burden (risk ratio {urban_cmp['risk_ratio'].iloc[0]:.2f}) and Q5 versus Q1 ACS deprivation proxy quintiles (risk ratio {dep_rr:.2f}). Because denominators are large, p-values should be interpreted alongside absolute differences and risk ratios rather than alone.

## Table 6. ZIP Classification Differences in Age 60+ Complexity

{markdown_table(zip_class_summary)}

Interpretation: Table 6 shows that the clearest ZIP-classification contrast is urban disadvantage. Urban Underserved ZIPs had age 60+ triple-burden prevalence of {zip_class_summary.loc[zip_class_summary['ZIP Classification'].eq('Urban Underserved'), 'Triple burden prevalence'].iloc[0]} and obesity with diabetes/hypertension among obese patients of {zip_class_summary.loc[zip_class_summary['ZIP Classification'].eq('Urban Underserved'), 'Obesity + DM/HTN among obese'].iloc[0]}. Urban Advantaged ZIPs were lower on both measures, with triple-burden prevalence of {zip_class_summary.loc[zip_class_summary['ZIP Classification'].eq('Urban Advantaged'), 'Triple burden prevalence'].iloc[0]} and complexity among obese patients of {zip_class_summary.loc[zip_class_summary['ZIP Classification'].eq('Urban Advantaged'), 'Obesity + DM/HTN among obese'].iloc[0]}. In contrast, broad Rural and Urban rows had nearly identical triple-burden prevalence ({zip_class_summary.loc[zip_class_summary['ZIP Classification'].eq('Rural'), 'Triple burden prevalence'].iloc[0]} vs {zip_class_summary.loc[zip_class_summary['ZIP Classification'].eq('Urban'), 'Triple burden prevalence'].iloc[0]}), suggesting that underserved status is more informative than rural/urban status alone.

## Table 7. Pairwise ZIP Classification Comparisons

{markdown_table(comparison_summary)}

Interpretation: Table 7 quantifies the contrasts visible in Table 6. Urban Underserved ZIPs had nearly double the age 60+ triple-burden prevalence of Urban Advantaged ZIPs ({comparison_summary.iloc[0]['Group A rate']} vs {comparison_summary.iloc[0]['Group B rate']}; risk ratio {comparison_summary.iloc[0]['Risk ratio']}; P value {comparison_summary.iloc[0]['P value']}). The complexity-among-obese contrast was smaller but still clinically relevant ({comparison_summary.iloc[1]['Group A rate']} vs {comparison_summary.iloc[1]['Group B rate']}; difference {comparison_summary.iloc[1]['Difference']}). Rural Underserved and Rural Advantaged ZIPs were much closer ({comparison_summary.iloc[2]['Group A rate']} vs {comparison_summary.iloc[2]['Group B rate']} for triple burden), showing that the disparity signal is strongest in the urban underserved comparison.

## Table 8. ACS Deprivation Proxy Quintiles

Official Neighborhood Atlas ADI was not applied because ADI is validated for census block groups and the Neighborhood Atlas does not provide a 5-digit ZIP/ZCTA ADI file. As an ecological sensitivity analysis, an ACS ZCTA deprivation proxy was created from poverty rate, unemployment rate, lower educational attainment, and lower median household income. Higher values indicate more socioeconomic deprivation.

{markdown_table(deprivation_quintile_report)}

Interpretation: Table 8 shows a monotonic social-gradient pattern. The least deprived quintile had triple-burden prevalence of {deprivation_quintile_report.iloc[0]['Triple burden prevalence']}, whereas the most deprived quintile had {deprivation_quintile_report.iloc[-1]['Triple burden prevalence']}. Complexity among obese patients also rose from {deprivation_quintile_report.iloc[0]['Complexity among obese']} in Q1 to {deprivation_quintile_report.iloc[-1]['Complexity among obese']} in Q5. The socioeconomic contrast is large: median poverty increased from {deprivation_quintile_report.iloc[0]['Median poverty']} to {deprivation_quintile_report.iloc[-1]['Median poverty']}, while median household income decreased from {deprivation_quintile_report.iloc[0]['Median household income']} to {deprivation_quintile_report.iloc[-1]['Median household income']}. This gives the project a publishable SDOH/disparities angle, with the important caveat that this is ecological and not patient-level ADI.

## Table 9. ACS Deprivation Proxy Correlations

{markdown_table(deprivation_correlation_report)}

Interpretation: Table 9 shows that higher ACS deprivation was moderately associated with higher shrunk WCHQ triple-burden prevalence across ZIPs (Spearman rho {deprivation_correlation_report.iloc[0]['Spearman rho']}; P value {deprivation_correlation_report.iloc[0]['P value']}). Poverty was positively associated with triple burden (rho {deprivation_correlation_report.loc[deprivation_correlation_report['Predictor'].eq('Poverty rate'), 'Spearman rho'].iloc[0]}), and median household income was inversely associated (rho {deprivation_correlation_report.loc[deprivation_correlation_report['Predictor'].eq('Median household income'), 'Spearman rho'].iloc[0]}). The annualized WCHQ burden-density association was weakly negative (rho {deprivation_correlation_report.iloc[1]['Spearman rho']}), which is plausible because that metric depends on local WCHQ capture relative to ZCTA population rather than disease concentration alone.

{density_section}

## Table 12. ZIP-Level Distribution of Age 60+ Risk

{markdown_table(distribution_report)}

Interpretation: Table 12 shows how much ZIP-level heterogeneity remains after applying a denominator threshold of at least 250 age 60+ WCHQ patients. The median ZIP had {distribution_report.loc[distribution_report['Metric'].eq('ZIP age 60+ triple-burden prevalence'), 'Median'].iloc[0]} triple-burden prevalence, while the 90th percentile reached {distribution_report.loc[distribution_report['Metric'].eq('ZIP age 60+ triple-burden prevalence'), 'P90'].iloc[0]} and the maximum was {distribution_report.loc[distribution_report['Metric'].eq('ZIP age 60+ triple-burden prevalence'), 'Max'].iloc[0]}. Complexity among obese patients was high across the distribution, with a median of {distribution_report.loc[distribution_report['Metric'].eq('ZIP age 60+ complexity among patients with obesity'), 'Median'].iloc[0]} and 90th percentile of {distribution_report.loc[distribution_report['Metric'].eq('ZIP age 60+ complexity among patients with obesity'), 'P90'].iloc[0]}. This supports reporting ZIP variation as a real planning signal, while still using shrinkage and denominator filters.

## Table 13. Convergent-Risk ZIPs

The convergent-risk index combines four ecological components: age 60+ triple-burden rate, age 60+ triple-burden volume, 2023 severe obesity rate, and meaningful BMI increase rate. It is a prioritization index, not a validated clinical prediction model.

{markdown_table(top_convergent)}

Interpretation: Table 13 identifies ZIPs where several risk layers converge. ZIP {top_convergent.iloc[0]['ZIP']} ranked first, with a convergent index of {top_convergent.iloc[0]['Index']}, shrunk triple-burden rate of {top_convergent.iloc[0]['Shrunk triple-burden rate']}, severe obesity of {top_convergent.iloc[0]['Severe obesity']}, BMI increase of at least 3 units of {top_convergent.iloc[0]['BMI increase 3+']}, and {top_convergent.iloc[0]['Triple-burden count']} age 60+ triple-burden patients. The top rows are dominated by Urban Underserved Milwaukee-area ZIPs, but the list also includes Urban and Rural ZIPs, suggesting the index can identify both disparity-driven and local-burden-driven priorities.

## Saved Outputs

- `analysis_outputs/data_quality_audit.md`
- `analysis_outputs/tables/table_00_population_description_summary.csv`
- `analysis_outputs/tables/table_01_age_phenotype_shift_2022_2024.csv`
- `analysis_outputs/tables/table_02_bmi_severity_by_age_2019_2023.csv`
- `analysis_outputs/tables/table_03_zip_classification_age60plus_2022_2024.csv`
- `analysis_outputs/tables/table_03c_zip_classification_burden_density_60plus.csv`
- `analysis_outputs/tables/table_04a_bmi_worsening_by_age.csv`
- `analysis_outputs/tables/table_05_zip_hotspots_60plus_2022_2024.csv`
- `analysis_outputs/tables/table_05b_zip_community_burden_density_60plus.csv`
- `analysis_outputs/tables/table_06_silent_risk_zip_candidates.csv`
- `analysis_outputs/tables/table_07_convergent_risk_zips.csv`
- `analysis_outputs/tables/table_09_statistical_tests_summary.csv`
- `analysis_outputs/tables/table_09b_zip_distribution_statistics.csv`
- `analysis_outputs/tables/table_10b_acs_deprivation_proxy_quintiles.csv`
- `analysis_outputs/tables/table_10c_acs_deprivation_proxy_correlations.csv`
- `analysis_outputs/tables/table_11_condition_coupling_by_age_2022_2024.csv`
- `analysis_outputs/tables/table_12_age_zip_classification_risk_tiers_2022_2024.csv`
- `analysis_outputs/figures/`

## Limitations to Preserve in Any Manuscript

- The two WCHQ extracts were generated for different purposes and cannot fully cross age, geography, BMI severity, BMI trend, and comorbidity.
- Suppressed cells are handled with interval and midpoint estimates, but the exact WCHQ suppression rule should be confirmed.
- ZIP-level analyses are ecological and should not be interpreted as patient-level risk prediction.
- 2025 is not used in primary analyses because the row count is lower than 2022-2024.
{census_limitation}
- The ACS deprivation proxy is ADI-like but is not the official Neighborhood Atlas ADI.
"""
    (OUT / "scientific_results.md").write_text(report)

    print(f"Analysis complete. Outputs saved to {OUT}")


if __name__ == "__main__":
    main()
