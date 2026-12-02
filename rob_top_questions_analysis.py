from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

from publishable_analysis import (
    OLDER_AGE_BANDS,
    PRIMARY_YEARS,
    OUT,
    add_ratio,
    age_sort_key,
    cochran_armitage_trend_test,
    format_p,
    format_p_text,
    markdown_table,
    pct,
    prepare_comorbidity,
    summarize_comorbidity,
    two_sided_normal_p,
    write_csv,
    zip_classification_map_from_bmi,
)


TABLE_DIR = OUT / "tables"
REPORT = OUT / "rob_top_questions_scientific_analysis.md"


def ensure_output() -> None:
    OUT.mkdir(exist_ok=True)
    TABLE_DIR.mkdir(exist_ok=True)


def odds_ratio_test(success_a: float, total_a: float, success_b: float, total_b: float) -> dict[str, float]:
    fail_a = total_a - success_a
    fail_b = total_b - success_b
    a, b, c, d = success_a, fail_a, success_b, fail_b
    if min(a, b, c, d) <= 0:
        a += 0.5
        b += 0.5
        c += 0.5
        d += 0.5
    odds_ratio = (a / b) / (c / d)
    se = math.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    log_or = math.log(odds_ratio)
    z = log_or / se
    return {
        "odds_ratio": odds_ratio,
        "odds_ratio_ci_low": math.exp(log_or - 1.96 * se),
        "odds_ratio_ci_high": math.exp(log_or + 1.96 * se),
        "z": z,
        "p_value": two_sided_normal_p(z),
    }


def rate_ratio(success_a: float, total_a: float, success_b: float, total_b: float) -> float:
    rate_a = success_a / total_a if total_a else np.nan
    rate_b = success_b / total_b if total_b else np.nan
    return rate_a / rate_b if rate_b else np.nan


def comparison_record(
    question: str,
    outcome: str,
    group_a: str,
    success_a: float,
    total_a: float,
    group_b: str,
    success_b: float,
    total_b: float,
) -> dict[str, float | str]:
    test = odds_ratio_test(success_a, total_a, success_b, total_b)
    rate_a = success_a / total_a if total_a else np.nan
    rate_b = success_b / total_b if total_b else np.nan
    return {
        "question": question,
        "outcome": outcome,
        "comparison": f"{group_a} vs {group_b}",
        "group_a": group_a,
        "group_a_success": success_a,
        "group_a_denominator": total_a,
        "group_a_rate": rate_a,
        "group_b": group_b,
        "group_b_success": success_b,
        "group_b_denominator": total_b,
        "group_b_rate": rate_b,
        "absolute_difference": rate_a - rate_b,
        "rate_ratio": rate_ratio(success_a, total_a, success_b, total_b),
        **test,
    }


def add_condition_coupling(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["any_diabetes_mid"] = (
        out["diabetes_only_mid"]
        + out["diabetes_hypertension_mid"]
        + out["obesity_diabetes_mid"]
        + out["triple_burden_mid"]
    )
    out["any_hypertension_mid"] = (
        out["hypertension_only_mid"]
        + out["diabetes_hypertension_mid"]
        + out["obesity_hypertension_mid"]
        + out["triple_burden_mid"]
    )
    out["diabetes_coupled_mid"] = (
        out["diabetes_hypertension_mid"] + out["obesity_diabetes_mid"] + out["triple_burden_mid"]
    )
    out["hypertension_coupled_mid"] = (
        out["diabetes_hypertension_mid"] + out["obesity_hypertension_mid"] + out["triple_burden_mid"]
    )
    out["obesity_coupled_mid"] = out["obesity_complex_mid"]
    out["obesity_coupled_to_dm_or_htn_rate"] = out["obesity_coupled_mid"] / out["any_obesity_mid"].replace(0, np.nan)
    out["diabetes_coupled_to_obesity_or_htn_rate"] = out["diabetes_coupled_mid"] / out["any_diabetes_mid"].replace(0, np.nan)
    out["hypertension_coupled_to_obesity_or_diabetes_rate"] = (
        out["hypertension_coupled_mid"] / out["any_hypertension_mid"].replace(0, np.nan)
    )
    out["triple_burden_among_obesity_rate"] = out["triple_burden_mid"] / out["any_obesity_mid"].replace(0, np.nan)
    out["triple_burden_among_diabetes_rate"] = out["triple_burden_mid"] / out["any_diabetes_mid"].replace(0, np.nan)
    out["triple_burden_among_hypertension_rate"] = out["triple_burden_mid"] / out["any_hypertension_mid"].replace(0, np.nan)
    return out


def add_risk_tiers(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["moderate_risk_mid"] = out["obesity_diabetes_mid"] + out["obesity_hypertension_mid"]
    out["lower_risk_rate_mid"] = out["obesity_only_mid"] / out["total_mid"].replace(0, np.nan)
    out["moderate_risk_rate_mid"] = out["moderate_risk_mid"] / out["total_mid"].replace(0, np.nan)
    out["highest_risk_rate_mid"] = out["triple_burden_mid"] / out["total_mid"].replace(0, np.nan)
    out["lower_risk_among_obese_mid"] = out["obesity_only_mid"] / out["any_obesity_mid"].replace(0, np.nan)
    out["moderate_risk_among_obese_mid"] = out["moderate_risk_mid"] / out["any_obesity_mid"].replace(0, np.nan)
    out["highest_risk_among_obese_mid"] = out["triple_burden_mid"] / out["any_obesity_mid"].replace(0, np.nan)
    return out


def format_rate_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    out = df[columns].copy()
    for col in out.columns:
        if "rate" in col or "prevalence" in col or "difference" in col or "among_obese" in col:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else pct(x, 1))
        elif col.endswith("_mid") or col.endswith("_count") or col.endswith("_denominator"):
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:,.0f}")
    return out


def format_stats_table(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["group_a_rate", "group_b_rate", "absolute_difference"]:
        if col in out:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else pct(x, 1))
    for col in ["rate_ratio", "odds_ratio", "odds_ratio_ci_low", "odds_ratio_ci_high"]:
        if col in out:
            out[col] = out[col].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    if "p_value" in out:
        out["p_value"] = out["p_value"].map(format_p)
    return out


def first_age_at_threshold(df: pd.DataFrame, col: str, threshold: float = 0.80) -> str:
    hit = df[df[col].ge(threshold)]
    if hit.empty:
        best = df.loc[df[col].idxmax()]
        return f"Not reached; maximum {pct(best[col], 1)} at age {best['Age Band']}"
    row = hit.iloc[0]
    return f"{row['Age Band']} ({pct(row[col], 1)})"


def stat_row(stats: pd.DataFrame, outcome: str, comparison: str) -> pd.Series:
    mask = stats["outcome"].eq(outcome) & stats["comparison"].eq(comparison)
    return stats.loc[mask].iloc[0]


def q3_contrast_row(stats: pd.DataFrame, outcome: str, age_band: str, contrast: str) -> pd.Series:
    mask = stats["outcome"].eq(outcome) & stats["age_band"].eq(age_band) & stats["contrast"].eq(contrast)
    return stats.loc[mask].iloc[0]


def ci_text(row: pd.Series) -> str:
    return f"{row['odds_ratio_ci_low']:.2f}-{row['odds_ratio_ci_high']:.2f}"


def pp_text(value: float, digits: int = 1) -> str:
    return pct(value, digits).replace("%", " percentage points")


def main() -> None:
    ensure_output()
    zip_map = zip_classification_map_from_bmi()
    comorb = prepare_comorbidity(zip_map)
    primary = comorb[comorb["Year"].isin(PRIMARY_YEARS)].copy()
    primary_older = primary[primary["Age Band"].isin(OLDER_AGE_BANDS)].copy()
    all_years_older = comorb[comorb["Year"].isin([2022, 2023, 2024, 2025]) & comorb["Age Band"].isin(OLDER_AGE_BANDS)].copy()

    base_metrics = [
        "obesity_only",
        "obesity_diabetes",
        "obesity_hypertension",
        "triple_burden",
        "diabetes_only",
        "hypertension_only",
        "diabetes_hypertension",
        "any_obesity",
        "obesity_complex",
    ]

    # Question 1: symmetric condition coupling by age.
    q1 = summarize_comorbidity(primary_older, ["Age Band"], base_metrics)
    q1 = add_condition_coupling(q1)
    q1["age_sort"] = q1["Age Band"].map(age_sort_key)
    q1 = q1.sort_values("age_sort").drop(columns=["age_sort"])
    write_csv(q1, "rob_q1_condition_coupling_by_age.csv")

    scores = pd.Series(range(1, len(q1) + 1), index=q1.index)
    trend_specs = [
        ("Obesity coupled to diabetes and/or hypertension", "obesity_coupled_mid", "any_obesity_mid", "obesity_coupled_to_dm_or_htn_rate"),
        ("Diabetes coupled to obesity and/or hypertension", "diabetes_coupled_mid", "any_diabetes_mid", "diabetes_coupled_to_obesity_or_htn_rate"),
        (
            "Hypertension coupled to obesity and/or diabetes",
            "hypertension_coupled_mid",
            "any_hypertension_mid",
            "hypertension_coupled_to_obesity_or_diabetes_rate",
        ),
        ("Triple burden among patients with obesity", "triple_burden_mid", "any_obesity_mid", "triple_burden_among_obesity_rate"),
    ]
    q1_stats = []
    age50 = q1[q1["Age Band"].eq("50-54")].iloc[0]
    for label, success_col, denominator_col, rate_col in trend_specs:
        trend = cochran_armitage_trend_test(q1[success_col], q1[denominator_col], scores)
        peak = q1.loc[q1[rate_col].idxmax()]
        q1_stats.append(
            {
                "analysis": "Cochran-Armitage trend by age band",
                "outcome": label,
                "comparison": "Age 50-54 to 80-85",
                "estimate_type": "z",
                "estimate": trend["z"],
                "p_value": trend["p_value"],
                "first_age_at_80pct": first_age_at_threshold(q1, rate_col),
                "peak_age": peak["Age Band"],
                "peak_rate": peak[rate_col],
            }
        )
        for age in ["70-74", "80-85"]:
            row = q1[q1["Age Band"].eq(age)].iloc[0]
            comp = comparison_record(
                "Q1",
                label,
                age,
                row[success_col],
                row[denominator_col],
                "50-54",
                age50[success_col],
                age50[denominator_col],
            )
            comp["analysis"] = "Age-band odds/rate comparison"
            comp["estimate_type"] = "odds ratio"
            comp["estimate"] = comp["odds_ratio"]
            comp["first_age_at_80pct"] = first_age_at_threshold(q1, rate_col)
            comp["peak_age"] = peak["Age Band"]
            comp["peak_rate"] = peak[rate_col]
            q1_stats.append(comp)
    q1_stats = pd.DataFrame(q1_stats)
    write_csv(q1_stats, "rob_q1_condition_coupling_statistics.csv")

    # Question 2: obesity-only to multimorbidity shift by age and year.
    q2_age = summarize_comorbidity(primary_older, ["Age Band"], base_metrics)
    q2_age = add_risk_tiers(q2_age)
    add_ratio(q2_age, "obesity_complex", "any_obesity", "obesity_complex_among_obese")
    add_ratio(q2_age, "triple_burden", "any_obesity", "triple_burden_among_obese")
    q2_age["age_sort"] = q2_age["Age Band"].map(age_sort_key)
    q2_age = q2_age.sort_values("age_sort").drop(columns=["age_sort"])
    write_csv(q2_age, "rob_q2_age_phenotype_shift_primary_2022_2024.csv")

    q2_year_age = summarize_comorbidity(all_years_older, ["Year", "Age Band"], base_metrics)
    q2_year_age = add_risk_tiers(q2_year_age)
    add_ratio(q2_year_age, "obesity_complex", "any_obesity", "obesity_complex_among_obese")
    add_ratio(q2_year_age, "triple_burden", "any_obesity", "triple_burden_among_obese")
    q2_year_age["analysis_role"] = np.where(q2_year_age["Year"].isin(PRIMARY_YEARS), "Primary", "2025 sensitivity/incomplete")
    q2_year_age["age_sort"] = q2_year_age["Age Band"].map(age_sort_key)
    q2_year_age = q2_year_age.sort_values(["Year", "age_sort"]).drop(columns=["age_sort"])
    write_csv(q2_year_age, "rob_q2_age_year_phenotype_shift_2022_2025.csv")

    q2_stats = []
    q2_scores = pd.Series(range(1, len(q2_age) + 1), index=q2_age.index)
    q2_specs = [
        ("Any-obesity prevalence", "any_obesity_mid", "total_mid", "any_obesity_rate_mid"),
        ("Obesity only among patients with obesity", "obesity_only_mid", "any_obesity_mid", "lower_risk_among_obese_mid"),
        ("Moderate risk among patients with obesity", "moderate_risk_mid", "any_obesity_mid", "moderate_risk_among_obese_mid"),
        ("Triple burden among patients with obesity", "triple_burden_mid", "any_obesity_mid", "highest_risk_among_obese_mid"),
        ("Obesity with diabetes and/or hypertension among patients with obesity", "obesity_complex_mid", "any_obesity_mid", "obesity_complex_among_obese_mid"),
        ("Triple-burden prevalence", "triple_burden_mid", "total_mid", "triple_burden_rate_mid"),
    ]
    q2_ref = q2_age[q2_age["Age Band"].eq("50-54")].iloc[0]
    for label, success_col, denominator_col, rate_col in q2_specs:
        trend = cochran_armitage_trend_test(q2_age[success_col], q2_age[denominator_col], q2_scores)
        peak = q2_age.loc[q2_age[rate_col].idxmax()]
        q2_stats.append(
            {
                "analysis": "Cochran-Armitage trend by age band",
                "outcome": label,
                "comparison": "Age 50-54 to 80-85",
                "estimate_type": "z",
                "estimate": trend["z"],
                "p_value": trend["p_value"],
                "peak_age": peak["Age Band"],
                "peak_rate": peak[rate_col],
            }
        )
        for age in ["70-74", "80-85"]:
            row = q2_age[q2_age["Age Band"].eq(age)].iloc[0]
            comp = comparison_record(
                "Q2",
                label,
                age,
                row[success_col],
                row[denominator_col],
                "50-54",
                q2_ref[success_col],
                q2_ref[denominator_col],
            )
            comp["analysis"] = "Age-band odds/rate comparison"
            comp["estimate_type"] = "odds ratio"
            comp["estimate"] = comp["odds_ratio"]
            comp["peak_age"] = peak["Age Band"]
            comp["peak_rate"] = peak[rate_col]
            q2_stats.append(comp)
    q2_stats = pd.DataFrame(q2_stats)
    write_csv(q2_stats, "rob_q2_phenotype_shift_statistics.csv")

    rank_cols = [
        "Age Band",
        "total_mid",
        "any_obesity_rate_mid",
        "obesity_complex_among_obese_mid",
        "highest_risk_among_obese_mid",
        "triple_burden_rate_mid",
        "triple_burden_mid",
    ]
    q2_rankings = q2_age[rank_cols].copy()
    q2_rankings["rank_by_complexity_among_obese"] = q2_rankings["obesity_complex_among_obese_mid"].rank(ascending=False, method="min")
    q2_rankings["rank_by_triple_burden_prevalence"] = q2_rankings["triple_burden_rate_mid"].rank(ascending=False, method="min")
    q2_rankings["rank_by_triple_burden_count"] = q2_rankings["triple_burden_mid"].rank(ascending=False, method="min")
    write_csv(q2_rankings, "rob_q2_age_band_rankings.csv")

    # Question 3: age-geography risk tiers.
    q3 = summarize_comorbidity(primary_older, ["ZIP Classification", "Age Band"], base_metrics)
    q3 = add_risk_tiers(q3)
    q3["age_sort"] = q3["Age Band"].map(age_sort_key)
    q3 = q3.sort_values(["ZIP Classification", "age_sort"]).drop(columns=["age_sort"])
    q3["highest_risk_rate_rank_within_age"] = q3.groupby("Age Band")["highest_risk_rate_mid"].rank(ascending=False, method="min")
    q3["highest_risk_count_rank_within_age"] = q3.groupby("Age Band")["triple_burden_mid"].rank(ascending=False, method="min")
    q3["moderate_or_high_mid"] = q3["moderate_risk_mid"] + q3["triple_burden_mid"]
    q3["moderate_or_high_rate_mid"] = q3["moderate_or_high_mid"] / q3["total_mid"].replace(0, np.nan)
    write_csv(q3, "rob_q3_age_zip_classification_risk_tiers.csv")

    q3_comparisons = []
    for age in OLDER_AGE_BANDS:
        age_rows = q3[q3["Age Band"].eq(age)].set_index("ZIP Classification")
        for group_a, group_b in [("Urban Underserved", "Urban Advantaged"), ("Rural Underserved", "Rural Advantaged")]:
            if group_a not in age_rows.index or group_b not in age_rows.index:
                continue
            a = age_rows.loc[group_a]
            b = age_rows.loc[group_b]
            for outcome, success_col, denominator_col in [
                ("Highest-risk triple-burden prevalence", "triple_burden_mid", "total_mid"),
                ("Moderate-or-high risk prevalence", "moderate_or_high_mid", "total_mid"),
                ("Highest-risk among patients with obesity", "triple_burden_mid", "any_obesity_mid"),
            ]:
                rec = comparison_record(
                    "Q3",
                    outcome,
                    f"{group_a}, age {age}",
                    a[success_col],
                    a[denominator_col],
                    f"{group_b}, age {age}",
                    b[success_col],
                    b[denominator_col],
                )
                rec["analysis"] = "ZIP-classification contrast within age band"
                rec["age_band"] = age
                rec["contrast"] = f"{group_a} vs {group_b}"
                q3_comparisons.append(rec)
    q3_comparisons = pd.DataFrame(q3_comparisons)
    write_csv(q3_comparisons, "rob_q3_age_zip_classification_comparisons.csv")

    q3_rank_rate = q3[q3["total_mid"].ge(250)].sort_values("highest_risk_rate_mid", ascending=False).head(25).copy()
    q3_rank_rate["ranking_basis"] = "Highest-risk prevalence"
    q3_rank_count = q3.sort_values("triple_burden_mid", ascending=False).head(25).copy()
    q3_rank_count["ranking_basis"] = "Highest-risk count"
    q3_rankings = pd.concat([q3_rank_rate, q3_rank_count], ignore_index=True)
    write_csv(q3_rankings, "rob_q3_age_geography_rankings.csv")

    # Report objects.
    q1_display = format_rate_table(
        q1,
        [
            "Age Band",
            "any_obesity_mid",
            "obesity_coupled_to_dm_or_htn_rate",
            "triple_burden_among_obesity_rate",
            "any_diabetes_mid",
            "diabetes_coupled_to_obesity_or_htn_rate",
            "any_hypertension_mid",
            "hypertension_coupled_to_obesity_or_diabetes_rate",
        ],
    ).rename(
        columns={
            "any_obesity_mid": "Obesity count",
            "obesity_coupled_to_dm_or_htn_rate": "Obesity coupled to DM/HTN",
            "triple_burden_among_obesity_rate": "Triple burden among obesity",
            "any_diabetes_mid": "Diabetes count",
            "diabetes_coupled_to_obesity_or_htn_rate": "Diabetes coupled to obesity/HTN",
            "any_hypertension_mid": "Hypertension count",
            "hypertension_coupled_to_obesity_or_diabetes_rate": "Hypertension coupled to obesity/DM",
        }
    )
    q1_stats_display = format_stats_table(
        q1_stats[
            [
                "analysis",
                "outcome",
                "comparison",
                "estimate_type",
                "estimate",
                "group_a_rate",
                "group_b_rate",
                "absolute_difference",
                "rate_ratio",
                "odds_ratio_ci_low",
                "odds_ratio_ci_high",
                "p_value",
                "first_age_at_80pct",
                "peak_age",
                "peak_rate",
            ]
        ].copy()
    )
    q1_stats_display["estimate"] = q1_stats_display["estimate"].map(
        lambda x: "" if pd.isna(x) else f"{x:.2f}" if isinstance(x, float) else x
    )
    q1_stats_display["peak_rate"] = q1_stats_display["peak_rate"].map(lambda x: "" if pd.isna(x) else pct(x, 1))

    q2_display = format_rate_table(
        q2_age,
        [
            "Age Band",
            "total_mid",
            "any_obesity_rate_mid",
            "lower_risk_among_obese_mid",
            "moderate_risk_among_obese_mid",
            "highest_risk_among_obese_mid",
            "obesity_complex_among_obese_mid",
            "triple_burden_rate_mid",
        ],
    ).rename(
        columns={
            "total_mid": "Denominator",
            "any_obesity_rate_mid": "Any obesity prevalence",
            "lower_risk_among_obese_mid": "Obesity only among obese",
            "moderate_risk_among_obese_mid": "Moderate risk among obese",
            "highest_risk_among_obese_mid": "Highest risk among obese",
            "obesity_complex_among_obese_mid": "Any DM/HTN among obese",
            "triple_burden_rate_mid": "Triple-burden prevalence",
        }
    )
    q2_stats_display = q2_stats[
        [
            "analysis",
            "outcome",
            "comparison",
            "estimate_type",
            "estimate",
            "group_a_rate",
            "group_b_rate",
            "absolute_difference",
            "rate_ratio",
            "odds_ratio_ci_low",
            "odds_ratio_ci_high",
            "p_value",
            "peak_age",
            "peak_rate",
        ]
    ].copy()
    q2_stats_display["estimate"] = q2_stats_display["estimate"].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    for col in ["group_a_rate", "group_b_rate", "absolute_difference", "peak_rate"]:
        q2_stats_display[col] = q2_stats_display[col].map(lambda x: "" if pd.isna(x) else pct(x, 1))
    for col in ["rate_ratio", "odds_ratio_ci_low", "odds_ratio_ci_high"]:
        q2_stats_display[col] = q2_stats_display[col].map(lambda x: "" if pd.isna(x) else f"{x:.2f}")
    q2_stats_display["p_value"] = q2_stats_display["p_value"].map(format_p)

    q2_year_display = q2_year_age[
        q2_year_age["Year"].isin([2022, 2024, 2025])
    ][
        [
            "Year",
            "Age Band",
            "analysis_role",
            "any_obesity_rate_mid",
            "obesity_complex_among_obese_mid",
            "highest_risk_among_obese_mid",
            "triple_burden_rate_mid",
        ]
    ].copy()
    for col in [
        "any_obesity_rate_mid",
        "obesity_complex_among_obese_mid",
        "highest_risk_among_obese_mid",
        "triple_burden_rate_mid",
    ]:
        q2_year_display[col] = q2_year_display[col].map(lambda x: pct(x, 1))
    q2_year_display = q2_year_display.rename(
        columns={
            "analysis_role": "Role",
            "any_obesity_rate_mid": "Any obesity",
            "obesity_complex_among_obese_mid": "DM/HTN among obese",
            "highest_risk_among_obese_mid": "Triple burden among obese",
            "triple_burden_rate_mid": "Triple-burden prevalence",
        }
    )

    q3_display = q3[
        q3["ZIP Classification"].isin(["Urban Underserved", "Urban Advantaged", "Rural Underserved", "Rural Advantaged", "Rural", "Urban"])
    ][
        [
            "ZIP Classification",
            "Age Band",
            "total_mid",
            "lower_risk_rate_mid",
            "moderate_risk_rate_mid",
            "highest_risk_rate_mid",
            "lower_risk_among_obese_mid",
            "moderate_risk_among_obese_mid",
            "highest_risk_among_obese_mid",
        ]
    ].copy()
    for col in ["total_mid"]:
        q3_display[col] = q3_display[col].map(lambda x: f"{x:,.0f}")
    for col in [
        "lower_risk_rate_mid",
        "moderate_risk_rate_mid",
        "highest_risk_rate_mid",
        "lower_risk_among_obese_mid",
        "moderate_risk_among_obese_mid",
        "highest_risk_among_obese_mid",
    ]:
        q3_display[col] = q3_display[col].map(lambda x: pct(x, 1))
    q3_display = q3_display.rename(
        columns={
            "total_mid": "Denominator",
            "lower_risk_rate_mid": "Lower-risk prevalence",
            "moderate_risk_rate_mid": "Moderate-risk prevalence",
            "highest_risk_rate_mid": "Highest-risk prevalence",
            "lower_risk_among_obese_mid": "Lower risk among obese",
            "moderate_risk_among_obese_mid": "Moderate risk among obese",
            "highest_risk_among_obese_mid": "Highest risk among obese",
        }
    )
    q3_comparison_display = format_stats_table(
        q3_comparisons[
            q3_comparisons["outcome"].eq("Highest-risk triple-burden prevalence")
        ][
            [
                "age_band",
                "contrast",
                "group_a_rate",
                "group_b_rate",
                "absolute_difference",
                "rate_ratio",
                "odds_ratio",
                "p_value",
            ]
        ].copy()
    )
    q3_ranking_display = q3_rankings[
        [
            "ranking_basis",
            "ZIP Classification",
            "Age Band",
            "total_mid",
            "triple_burden_mid",
            "highest_risk_rate_mid",
            "moderate_risk_rate_mid",
            "lower_risk_rate_mid",
        ]
    ].head(20).copy()
    for col in ["total_mid", "triple_burden_mid"]:
        q3_ranking_display[col] = q3_ranking_display[col].map(lambda x: f"{x:,.0f}")
    for col in ["highest_risk_rate_mid", "moderate_risk_rate_mid", "lower_risk_rate_mid"]:
        q3_ranking_display[col] = q3_ranking_display[col].map(lambda x: pct(x, 1))
    q3_ranking_display = q3_ranking_display.rename(
        columns={
            "ranking_basis": "Ranking basis",
            "total_mid": "Denominator",
            "triple_burden_mid": "Highest-risk count",
            "highest_risk_rate_mid": "Highest-risk prevalence",
            "moderate_risk_rate_mid": "Moderate-risk prevalence",
            "lower_risk_rate_mid": "Lower-risk prevalence",
        }
    )

    q1_obesity70 = q1[q1["Age Band"].eq("70-74")].iloc[0]
    q1_obesity80 = q1[q1["Age Band"].eq("80-85")].iloc[0]
    q2_first = q2_age[q2_age["Age Band"].eq("50-54")].iloc[0]
    q2_oldest = q2_age[q2_age["Age Band"].eq("80-85")].iloc[0]
    q2_peak_triple = q2_age.loc[q2_age["triple_burden_rate_mid"].idxmax()]
    uu_7074 = q3[(q3["ZIP Classification"].eq("Urban Underserved")) & (q3["Age Band"].eq("70-74"))].iloc[0]
    ua_7074 = q3[(q3["ZIP Classification"].eq("Urban Advantaged")) & (q3["Age Band"].eq("70-74"))].iloc[0]
    uu_5054 = q3[(q3["ZIP Classification"].eq("Urban Underserved")) & (q3["Age Band"].eq("50-54"))].iloc[0]
    uu_7579 = q3[(q3["ZIP Classification"].eq("Urban Underserved")) & (q3["Age Band"].eq("75-79"))].iloc[0]
    uu_8085 = q3[(q3["ZIP Classification"].eq("Urban Underserved")) & (q3["Age Band"].eq("80-85"))].iloc[0]
    q2_2025_50 = q2_year_age[(q2_year_age["Year"].eq(2025)) & (q2_year_age["Age Band"].eq("50-54"))].iloc[0]
    q2_2025_80 = q2_year_age[(q2_year_age["Year"].eq(2025)) & (q2_year_age["Age Band"].eq("80-85"))].iloc[0]
    q1_obesity_trend = stat_row(q1_stats, "Obesity coupled to diabetes and/or hypertension", "Age 50-54 to 80-85")
    q1_obesity70_comp = stat_row(q1_stats, "Obesity coupled to diabetes and/or hypertension", "70-74 vs 50-54")
    q1_obesity80_comp = stat_row(q1_stats, "Obesity coupled to diabetes and/or hypertension", "80-85 vs 50-54")
    q1_triple_trend = stat_row(q1_stats, "Triple burden among patients with obesity", "Age 50-54 to 80-85")
    q1_triple70_comp = stat_row(q1_stats, "Triple burden among patients with obesity", "70-74 vs 50-54")
    q1_triple80_comp = stat_row(q1_stats, "Triple burden among patients with obesity", "80-85 vs 50-54")
    q1_diabetes_trend = stat_row(q1_stats, "Diabetes coupled to obesity and/or hypertension", "Age 50-54 to 80-85")
    q1_diabetes80_comp = stat_row(q1_stats, "Diabetes coupled to obesity and/or hypertension", "80-85 vs 50-54")
    q1_htn_trend = stat_row(q1_stats, "Hypertension coupled to obesity and/or diabetes", "Age 50-54 to 80-85")
    q1_htn80_comp = stat_row(q1_stats, "Hypertension coupled to obesity and/or diabetes", "80-85 vs 50-54")
    q2_any_obesity_trend = stat_row(q2_stats, "Any-obesity prevalence", "Age 50-54 to 80-85")
    q2_any_obesity80_comp = stat_row(q2_stats, "Any-obesity prevalence", "80-85 vs 50-54")
    q2_obesity_only_trend = stat_row(q2_stats, "Obesity only among patients with obesity", "Age 50-54 to 80-85")
    q2_obesity_only80_comp = stat_row(q2_stats, "Obesity only among patients with obesity", "80-85 vs 50-54")
    q2_moderate80_comp = stat_row(q2_stats, "Moderate risk among patients with obesity", "80-85 vs 50-54")
    q2_triple_trend = stat_row(q2_stats, "Triple burden among patients with obesity", "Age 50-54 to 80-85")
    q2_triple70_comp = stat_row(q2_stats, "Triple burden among patients with obesity", "70-74 vs 50-54")
    q2_triple80_comp = stat_row(q2_stats, "Triple burden among patients with obesity", "80-85 vs 50-54")
    q2_complex_trend = stat_row(
        q2_stats,
        "Obesity with diabetes and/or hypertension among patients with obesity",
        "Age 50-54 to 80-85",
    )
    q2_complex70_comp = stat_row(
        q2_stats,
        "Obesity with diabetes and/or hypertension among patients with obesity",
        "70-74 vs 50-54",
    )
    q2_complex80_comp = stat_row(
        q2_stats,
        "Obesity with diabetes and/or hypertension among patients with obesity",
        "80-85 vs 50-54",
    )
    q2_triple_prev70_comp = stat_row(q2_stats, "Triple-burden prevalence", "70-74 vs 50-54")
    q3_urban_5054 = q3_contrast_row(q3_comparisons, "Highest-risk triple-burden prevalence", "50-54", "Urban Underserved vs Urban Advantaged")
    q3_urban_7074 = q3_contrast_row(q3_comparisons, "Highest-risk triple-burden prevalence", "70-74", "Urban Underserved vs Urban Advantaged")
    q3_urban_8085 = q3_contrast_row(q3_comparisons, "Highest-risk triple-burden prevalence", "80-85", "Urban Underserved vs Urban Advantaged")
    q3_rural_7579 = q3_contrast_row(q3_comparisons, "Highest-risk triple-burden prevalence", "75-79", "Rural Underserved vs Rural Advantaged")
    q3_rural_8085 = q3_contrast_row(q3_comparisons, "Highest-risk triple-burden prevalence", "80-85", "Rural Underserved vs Rural Advantaged")
    q3_top_rate = q3_rank_rate.iloc[0]
    q3_second_rate = q3_rank_rate.iloc[1]
    q3_third_rate = q3_rank_rate.iloc[2]

    report = f"""# Rob Top Three Questions: Systematic Scientific Analysis

Generated: 2026-05-27

## Data and Statistical Approach

The analyses use the WCHQ aggregate comorbidity extract by year, ZIP, and age band. The primary window is 2022-2024 because 2025 appears incomplete and is treated as sensitivity-only. Counts marked as suppressed are handled with the same midpoint suppression approach used in the main analysis.

For each research question, results include descriptive counts/rates, age trends, odds ratios or rate ratios for clinically relevant contrasts, rankings where useful, and a plain-language interpretation. Statistical tests are based on aggregate binomial approximations and should be interpreted as descriptive/inferential support, not causal or patient-level longitudinal inference.

## Research Question 1

**Question:** At what age does one chronic condition become more strongly coupled to the other chronic conditions: obesity, diabetes, and hypertension?

**Hypothesis:** Coupling between obesity and cardiometabolic disease increases with age, and obesity becomes a predominantly multimorbidity phenotype in later life.

**Primary endpoints:**

- Obesity coupling: among patients with obesity, the percentage who also have diabetes and/or hypertension.
- Diabetes coupling: among patients with diabetes, the percentage who also have obesity and/or hypertension.
- Hypertension coupling: among patients with hypertension, the percentage who also have obesity and/or diabetes.
- Triple burden among each index condition.

### Q1 Descriptive Results

{markdown_table(q1_display)}

**Interpretation:** Obesity coupling rises strongly across age: {pct(q2_first['obesity_complex_among_obese_mid'], 1)} of obese patients at age 50-54 had diabetes and/or hypertension, increasing to {pct(q1_obesity70['obesity_coupled_to_dm_or_htn_rate'], 1)} by age 70-74 and {pct(q1_obesity80['obesity_coupled_to_dm_or_htn_rate'], 1)} by age 80-85. Using an 80% threshold, obesity first becomes strongly coupled at age 70-74. Diabetes is already highly coupled at age 50-54 ({pct(q1.iloc[0]['diabetes_coupled_to_obesity_or_htn_rate'], 1)}) and remains high. Hypertension moves in the opposite direction, from {pct(q1.iloc[0]['hypertension_coupled_to_obesity_or_diabetes_rate'], 1)} at age 50-54 to {pct(q1.iloc[-1]['hypertension_coupled_to_obesity_or_diabetes_rate'], 1)} at age 80-85, suggesting that hypertension becomes less specific as a multimorbidity marker in advanced age.

### Q1 Statistical Results

{markdown_table(q1_stats_display, max_rows=20)}

**Results readout:** Obesity showed the clearest age-dependent coupling signal. Among patients with obesity, the proportion with diabetes and/or hypertension increased from {pct(q2_first['obesity_complex_among_obese_mid'], 1)} at age 50-54 to {pct(q1_obesity70['obesity_coupled_to_dm_or_htn_rate'], 1)} at age 70-74 and {pct(q1_obesity80['obesity_coupled_to_dm_or_htn_rate'], 1)} at age 80-85 (trend z={q1_obesity_trend['estimate']:.2f}, p{format_p_text(q1_obesity_trend['p_value'])}). Compared with age 50-54, the odds of obesity being coupled to diabetes and/or hypertension were nearly three-fold higher at age 70-74 (OR {q1_obesity70_comp['odds_ratio']:.2f}, 95% CI {ci_text(q1_obesity70_comp)}; absolute difference {pp_text(q1_obesity70_comp['absolute_difference'])}) and more than three-fold higher at age 80-85 (OR {q1_obesity80_comp['odds_ratio']:.2f}, 95% CI {ci_text(q1_obesity80_comp)}; absolute difference {pp_text(q1_obesity80_comp['absolute_difference'])}). Triple burden among patients with obesity also rose materially, from {pct(q2_first['highest_risk_among_obese_mid'], 1)} at age 50-54 to {pct(q1_obesity70['triple_burden_among_obesity_rate'], 1)} at age 70-74 and {pct(q1_obesity80['triple_burden_among_obesity_rate'], 1)} at age 80-85 (trend z={q1_triple_trend['estimate']:.2f}, p{format_p_text(q1_triple_trend['p_value'])}; OR for 80-85 vs 50-54 {q1_triple80_comp['odds_ratio']:.2f}, 95% CI {ci_text(q1_triple80_comp)}).

**Interpretation for reviewers:** The most publishable Q1 finding is not simply that cardiometabolic conditions accumulate with age. The more specific result is asymmetric coupling. Diabetes was already highly coupled at age 50-54 ({pct(q1.iloc[0]['diabetes_coupled_to_obesity_or_htn_rate'], 1)}) and changed only modestly by age 80-85 ({pct(q1.iloc[-1]['diabetes_coupled_to_obesity_or_htn_rate'], 1)}; OR {q1_diabetes80_comp['odds_ratio']:.2f}, 95% CI {ci_text(q1_diabetes80_comp)}; trend z={q1_diabetes_trend['estimate']:.2f}, p{format_p_text(q1_diabetes_trend['p_value'])}). Hypertension moved in the opposite direction: the share of hypertension patients with obesity and/or diabetes fell from {pct(q1.iloc[0]['hypertension_coupled_to_obesity_or_diabetes_rate'], 1)} to {pct(q1.iloc[-1]['hypertension_coupled_to_obesity_or_diabetes_rate'], 1)} (OR {q1_htn80_comp['odds_ratio']:.2f}, 95% CI {ci_text(q1_htn80_comp)}; trend z={q1_htn_trend['estimate']:.2f}, p{format_p_text(q1_htn_trend['p_value'])}). This makes obesity the index condition whose meaning changes most across older age: by age 70-74, obesity has shifted from a condition that is often isolated to a condition that is usually embedded in diabetes and/or hypertension.

**Scientific answer:** The most interpretable inflection is for obesity. Obesity crosses the strong-coupling threshold at age 70-74, when {pct(q1_obesity70['obesity_coupled_to_dm_or_htn_rate'], 1)} of obese patients also have diabetes and/or hypertension. Diabetes is already coupled before age 50-54 in this dataset, while hypertension becomes increasingly common without necessarily indicating obesity or diabetes.

## Research Question 2

**Question:** Does obesity in later life shift from a "weight problem" to a "multimorbidity problem" among adults age 50+?

**Hypothesis:** Across older age bands, obesity-only becomes less common among obese patients, while obesity plus diabetes and/or hypertension becomes more common.

**Primary endpoints:**

- Lower risk: obesity only.
- Moderate risk: obesity plus diabetes or obesity plus hypertension.
- Highest risk: obesity plus diabetes plus hypertension.
- Obesity complexity: any diabetes and/or hypertension among patients with obesity.

### Q2 Primary Age-Band Results, 2022-2024

{markdown_table(q2_display)}

**Results readout:** The primary 2022-2024 table shows two opposing age gradients. Any-obesity prevalence decreased from {pct(q2_first['any_obesity_rate_mid'], 1)} at age 50-54 to {pct(q2_oldest['any_obesity_rate_mid'], 1)} at age 80-85, but the composition of obesity became more clinically complex. Among patients with obesity, obesity-only declined from {pct(q2_first['lower_risk_among_obese_mid'], 1)} at age 50-54 to {pct(q2_oldest['lower_risk_among_obese_mid'], 1)} at age 80-85. Over the same age range, moderate-risk obesity rose from {pct(q2_first['moderate_risk_among_obese_mid'], 1)} to {pct(q2_oldest['moderate_risk_among_obese_mid'], 1)}, and highest-risk obesity with both diabetes and hypertension rose from {pct(q2_first['highest_risk_among_obese_mid'], 1)} to {pct(q2_oldest['highest_risk_among_obese_mid'], 1)}. The population-level triple-burden rate peaked at age {q2_peak_triple['Age Band']} ({pct(q2_peak_triple['triple_burden_rate_mid'], 1)}), indicating that ages 70-79 carry the greatest visible WCHQ burden even though obesity prevalence itself is lower than at age 50-54.

**Interpretation:** This table directly supports the phenotype-shift hypothesis. Any-obesity prevalence declines from {pct(q2_first['any_obesity_rate_mid'], 1)} at age 50-54 to {pct(q2_oldest['any_obesity_rate_mid'], 1)} at age 80-85. However, any diabetes/hypertension among obese patients increases from {pct(q2_first['obesity_complex_among_obese_mid'], 1)} to {pct(q2_oldest['obesity_complex_among_obese_mid'], 1)}. Obesity-only falls sharply among obese patients, while the highest-risk triple-burden share rises from {pct(q2_first['highest_risk_among_obese_mid'], 1)} at age 50-54 to a peak of {pct(q2_age['highest_risk_among_obese_mid'].max(), 1)}. Triple-burden prevalence among all WCHQ patients peaks at age {q2_peak_triple['Age Band']} ({pct(q2_peak_triple['triple_burden_rate_mid'], 1)}).

### Q2 Year-Specific Sensitivity, 2022-2025

{markdown_table(q2_year_display, max_rows=24)}

**Results readout:** The year-specific sensitivity table preserves the same age gradient in each displayed year. In 2025, which is treated as incomplete, any-obesity prevalence decreased from {pct(q2_2025_50['any_obesity_rate_mid'], 1)} at age 50-54 to {pct(q2_2025_80['any_obesity_rate_mid'], 1)} at age 80-85, while diabetes and/or hypertension among obese patients increased from {pct(q2_2025_50['obesity_complex_among_obese_mid'], 1)} to {pct(q2_2025_80['obesity_complex_among_obese_mid'], 1)}. Triple burden among obese patients also increased from {pct(q2_2025_50['highest_risk_among_obese_mid'], 1)} to {pct(q2_2025_80['highest_risk_among_obese_mid'], 1)}. The 2025 levels are generally lower than 2022 and 2024, so they should be used as directional support rather than as a primary incidence or prevalence estimate.

**Interpretation:** The age pattern is consistent within individual years, but 2025 should be treated as sensitivity-only until WCHQ confirms completeness. The primary manuscript inference should emphasize 2022-2024, with 2025 either excluded or placed in an appendix.

### Q2 Statistical Results

{markdown_table(q2_stats_display, max_rows=20)}

**Results readout:** The statistical contrasts quantify the phenotype shift. Any-obesity prevalence declined strongly across age bands (trend z={q2_any_obesity_trend['estimate']:.2f}, p{format_p_text(q2_any_obesity_trend['p_value'])}); by age 80-85, the odds of having obesity were about half those at age 50-54 (OR {q2_any_obesity80_comp['odds_ratio']:.2f}, 95% CI {ci_text(q2_any_obesity80_comp)}; absolute difference {pp_text(q2_any_obesity80_comp['absolute_difference'])}). In the opposite direction, obesity-only among obese patients declined sharply (trend z={q2_obesity_only_trend['estimate']:.2f}, p{format_p_text(q2_obesity_only_trend['p_value'])}; OR for 80-85 vs 50-54 {q2_obesity_only80_comp['odds_ratio']:.2f}, 95% CI {ci_text(q2_obesity_only80_comp)}), while obesity with diabetes and/or hypertension rose strongly (trend z={q2_complex_trend['estimate']:.2f}, p{format_p_text(q2_complex_trend['p_value'])}). Compared with age 50-54, obesity with diabetes and/or hypertension was higher at age 70-74 (OR {q2_complex70_comp['odds_ratio']:.2f}, 95% CI {ci_text(q2_complex70_comp)}; absolute difference {pp_text(q2_complex70_comp['absolute_difference'])}) and age 80-85 (OR {q2_complex80_comp['odds_ratio']:.2f}, 95% CI {ci_text(q2_complex80_comp)}; absolute difference {pp_text(q2_complex80_comp['absolute_difference'])}). Triple burden among obese patients approximately doubled in odds by later life (70-74 vs 50-54 OR {q2_triple70_comp['odds_ratio']:.2f}, 95% CI {ci_text(q2_triple70_comp)}; 80-85 vs 50-54 OR {q2_triple80_comp['odds_ratio']:.2f}, 95% CI {ci_text(q2_triple80_comp)}), and the population-level triple-burden prevalence was higher at 70-74 than at 50-54 (OR {q2_triple_prev70_comp['odds_ratio']:.2f}, 95% CI {ci_text(q2_triple_prev70_comp)}; absolute difference {pp_text(q2_triple_prev70_comp['absolute_difference'])}).

**Interpretation for reviewers:** Q2 is the strongest manuscript anchor because it separates prevalence from phenotype. A simple obesity-prevalence analysis would conclude that obesity becomes less common with age. The multimorbidity analysis gives a more clinically interesting result: when obesity is present in later life, it is much less likely to appear alone and much more likely to occur with diabetes and/or hypertension. This supports framing obesity in adults age 70+ as a cardiometabolic complexity marker rather than only a weight-status measure.

**Scientific answer:** Yes. Later-life obesity shifts from an isolated obesity phenotype toward a multimorbidity phenotype. The strongest statistical support is the opposite direction of two age trends: any-obesity prevalence declines with age, while obesity with diabetes and/or hypertension among obese patients increases strongly with age.

## Research Question 3

**Question:** Can we identify age-geography risk tiers for administrator action?

**Hypothesis:** Age band plus ZIP classification identifies actionable differences in lower, moderate, and highest cardiometabolic obesity risk.

**Risk-tier definitions:**

- Lower risk: obesity only.
- Moderate risk: obesity plus diabetes or obesity plus hypertension.
- Highest risk: obesity plus diabetes plus hypertension.

### Q3 Risk-Tier Matrix by Age Band and ZIP Classification

{markdown_table(q3_display, max_rows=42)}

**Results readout:** The matrix shows that age-geography risk tiers are feasible and clinically interpretable. In Urban Underserved ZIPs, lower-risk obesity-only prevalence declined from {pct(uu_5054['lower_risk_rate_mid'], 1)} at age 50-54 to {pct(uu_8085['lower_risk_rate_mid'], 1)} at age 80-85. In the same ZIP class, highest-risk prevalence was already {pct(uu_5054['highest_risk_rate_mid'], 1)} at age 50-54, rose to {pct(uu_7074['highest_risk_rate_mid'], 1)} at age 70-74, and remained {pct(uu_8085['highest_risk_rate_mid'], 1)} at age 80-85. Among obese patients living in Urban Underserved ZIPs, nearly half were in the highest-risk tier by age 70-74 ({pct(uu_7074['highest_risk_among_obese_mid'], 1)}) and age 75-79 ({pct(uu_7579['highest_risk_among_obese_mid'], 1)}). This pattern identifies a narrow, high-yield administrative target: older adults with obesity in Urban Underserved ZIPs are disproportionately likely to have the full obesity-diabetes-hypertension phenotype.

**Interpretation:** The matrix separates obesity burden into clinically meaningful administrative strata. For example, in Urban Underserved ZIPs, lower-risk obesity-only prevalence declines from {pct(q3[(q3['ZIP Classification'].eq('Urban Underserved')) & (q3['Age Band'].eq('50-54'))]['lower_risk_rate_mid'].iloc[0], 1)} at age 50-54 to {pct(q3[(q3['ZIP Classification'].eq('Urban Underserved')) & (q3['Age Band'].eq('80-85'))]['lower_risk_rate_mid'].iloc[0], 1)} at age 80-85, while highest-risk prevalence peaks at age 70-74 ({pct(uu_7074['highest_risk_rate_mid'], 1)}). This is exactly the kind of age-geography tiering administrators can use for outreach, care-management planning, or local prioritization.

### Q3 ZIP-Classification Contrasts

{markdown_table(q3_comparison_display, max_rows=28)}

**Results readout:** Urban underserved disadvantage was large and persistent. At age 50-54, highest-risk prevalence was {pct(q3_urban_5054['group_a_rate'], 1)} in Urban Underserved ZIPs versus {pct(q3_urban_5054['group_b_rate'], 1)} in Urban Advantaged ZIPs (absolute difference {pp_text(q3_urban_5054['absolute_difference'])}; rate ratio {q3_urban_5054['rate_ratio']:.2f}; OR {q3_urban_5054['odds_ratio']:.2f}; p{format_p_text(q3_urban_5054['p_value'])}). The disparity persisted at age 70-74 ({pct(q3_urban_7074['group_a_rate'], 1)} vs {pct(q3_urban_7074['group_b_rate'], 1)}; absolute difference {pp_text(q3_urban_7074['absolute_difference'])}; rate ratio {q3_urban_7074['rate_ratio']:.2f}; OR {q3_urban_7074['odds_ratio']:.2f}; p{format_p_text(q3_urban_7074['p_value'])}) and age 80-85 ({pct(q3_urban_8085['group_a_rate'], 1)} vs {pct(q3_urban_8085['group_b_rate'], 1)}; absolute difference {pp_text(q3_urban_8085['absolute_difference'])}; rate ratio {q3_urban_8085['rate_ratio']:.2f}; OR {q3_urban_8085['odds_ratio']:.2f}; p{format_p_text(q3_urban_8085['p_value'])}). Rural underserved-advantaged contrasts were much smaller and attenuated in the oldest age bands, including no clear difference at age 75-79 (absolute difference {pp_text(q3_rural_7579['absolute_difference'])}; OR {q3_rural_7579['odds_ratio']:.2f}; p{format_p_text(q3_rural_7579['p_value'])}) and age 80-85 (absolute difference {pp_text(q3_rural_8085['absolute_difference'])}; OR {q3_rural_8085['odds_ratio']:.2f}; p{format_p_text(q3_rural_8085['p_value'])}).

**Interpretation for reviewers:** Q3 adds the translational layer that a prevalence-only analysis would miss. The strongest geographic contrast is not rurality by itself; it is the Urban Underserved classification. The urban underserved rate ratios remain near two-fold across late-life age bands even when absolute obesity prevalence declines, which supports a risk-tier framework for health-system planning, quality-improvement outreach, and place-informed cardiometabolic disease management.

**Interpretation:** Urban underserved disadvantage remains visible across age bands. At age 70-74, Urban Underserved ZIPs had highest-risk prevalence of {pct(uu_7074['highest_risk_rate_mid'], 1)} compared with {pct(ua_7074['highest_risk_rate_mid'], 1)} in Urban Advantaged ZIPs. These contrasts should be reported with absolute differences and rate/odds ratios because large denominators can make small contrasts statistically significant.

### Q3 Ranked Age-Geography Cells

{markdown_table(q3_ranking_display, max_rows=20)}

**Results readout:** The ranking table turns the matrix into an action list. The highest-rate cell was Urban Underserved age 70-74, with {q3_top_rate['triple_burden_mid']:,.0f} highest-risk patients among {q3_top_rate['total_mid']:,.0f} total patients and a highest-risk prevalence of {pct(q3_top_rate['highest_risk_rate_mid'], 1)}. The next two highest-rate cells were also Urban Underserved: age 65-69 ({q3_second_rate['triple_burden_mid']:,.0f} highest-risk patients; {pct(q3_second_rate['highest_risk_rate_mid'], 1)}) and age 75-79 ({q3_third_rate['triple_burden_mid']:,.0f} highest-risk patients; {pct(q3_third_rate['highest_risk_rate_mid'], 1)}). The top seven prevalence-ranked cells were all Urban Underserved, spanning age 50-54 through 80-85, indicating that this classification consistently identifies concentration of obesity-related multimorbidity rather than a single isolated age stratum.

**Interpretation for reviewers:** Administrators often need two rankings at once: concentration for targeting and count for workload. These results provide both. Urban Underserved older adults should be prioritized when the goal is to reduce inequity or identify high-risk concentration, while the full saved ranking file can be used to select high-count cells for staffing, registry management, and outreach volume planning.

**Interpretation:** Ranking helps convert the epidemiology into an action list. High-rate cells identify concentration, while high-count cells identify service burden. The ranking table is therefore best used as a two-axis administrative tool: rate for inequity/concentration and count for operational workload.

## Recommended Manuscript Framing

The strongest scientific manuscript should center Research Question 2: obesity in later life shifts from a weight-status phenotype to a cardiometabolic multimorbidity phenotype. Research Question 1 provides the formal coupling analysis showing that obesity crosses a strong-coupling threshold around age 70-74. Research Question 3 provides the translational output: age-geography risk tiers that administrators can act on.

## Saved Tables

- `analysis_outputs/tables/rob_q1_condition_coupling_by_age.csv`
- `analysis_outputs/tables/rob_q1_condition_coupling_statistics.csv`
- `analysis_outputs/tables/rob_q2_age_phenotype_shift_primary_2022_2024.csv`
- `analysis_outputs/tables/rob_q2_age_year_phenotype_shift_2022_2025.csv`
- `analysis_outputs/tables/rob_q2_phenotype_shift_statistics.csv`
- `analysis_outputs/tables/rob_q2_age_band_rankings.csv`
- `analysis_outputs/tables/rob_q3_age_zip_classification_risk_tiers.csv`
- `analysis_outputs/tables/rob_q3_age_zip_classification_comparisons.csv`
- `analysis_outputs/tables/rob_q3_age_geography_rankings.csv`
"""
    REPORT.write_text(report)
    print(f"Wrote {REPORT}")


if __name__ == "__main__":
    main()
