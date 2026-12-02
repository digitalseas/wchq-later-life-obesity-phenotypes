"""Reproduce Supplementary Tables S1, S2, and 2024 single-year sensitivity analysis.

Manuscript:
    "Declining prevalence, rising complexity: later-life obesity phenotypes and
    implications for community chronic disease surveillance and prevention"
    Robert Frediani, Jake Luo, Jennifer T. Fink, Delaney Stelsel

Usage:
    Place the WCHQ source workbooks in the repository root (or pass --comorbidity-file)
    and run:
        python reproduce_supplementary_tables.py
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from publishable_analysis import (
    COMORBIDITY_FILE,
    CONDITION_COLS,
    OLDER_AGE_BANDS,
    OUT,
    PRIMARY_YEARS,
    SUPPRESSED_MIDPOINT,
    SUPPRESSED_UPPER,
    age_sort_key,
    as_number,
    cochran_armitage_trend_test,
    is_suppressed,
    prepare_comorbidity,
    summarize_comorbidity,
    zip_classification_map_from_bmi,
)
from rob_top_questions_analysis import add_condition_coupling, add_risk_tiers, odds_ratio_test

BASE_METRICS = [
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


def format_exact_p(z: float) -> str:
    """Return exact two-sided normal P-value string, reporting < 1e-300 below underflow."""
    p = math.erfc(abs(z) / math.sqrt(2.0))
    if p == 0.0 or p < 1e-300:
        return "< 1e-300"
    return f"{p:.2e}"


def build_panel_a(q: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in q.iterrows():
        n_all = r["total_mid"]
        n_ob = r["any_obesity_mid"]
        rows.append(
            {
                "Age band (years)": r["Age Band"],
                "All adults, N": round(n_all),
                "Adults with obesity, n": round(n_ob),
                "Obesity % of N": round(100.0 * n_ob / n_all, 1),
                "Obesity only, n": round(r["obesity_only_mid"]),
                "Obesity only %": round(100.0 * r["obesity_only_mid"] / n_ob, 1),
                "Obesity + hypertension only, n": round(r["obesity_hypertension_mid"]),
                "Obesity + hypertension only %": round(100.0 * r["obesity_hypertension_mid"] / n_ob, 1),
                "Obesity + diabetes only, n": round(r["obesity_diabetes_mid"]),
                "Obesity + diabetes only %": round(100.0 * r["obesity_diabetes_mid"] / n_ob, 1),
                "Obesity + diabetes + hypertension, n": round(r["triple_burden_mid"]),
                "Obesity + diabetes + hypertension %": round(100.0 * r["triple_burden_mid"] / n_ob, 1),
                "Obesity with diabetes and/or hypertension, n": round(r["obesity_complex_mid"]),
                "Obesity with diabetes and/or hypertension %": round(100.0 * r["obesity_complex_mid"] / n_ob, 1),
            }
        )
    tot_n = q["total_mid"].sum()
    tot_ob = q["any_obesity_mid"].sum()
    rows.append(
        {
            "Age band (years)": "Total",
            "All adults, N": round(tot_n),
            "Adults with obesity, n": round(tot_ob),
            "Obesity % of N": round(100.0 * tot_ob / tot_n, 1),
            "Obesity only, n": round(q["obesity_only_mid"].sum()),
            "Obesity only %": round(100.0 * q["obesity_only_mid"].sum() / tot_ob, 1),
            "Obesity + hypertension only, n": round(q["obesity_hypertension_mid"].sum()),
            "Obesity + hypertension only %": round(100.0 * q["obesity_hypertension_mid"].sum() / tot_ob, 1),
            "Obesity + diabetes only, n": round(q["obesity_diabetes_mid"].sum()),
            "Obesity + diabetes only %": round(100.0 * q["obesity_diabetes_mid"].sum() / tot_ob, 1),
            "Obesity + diabetes + hypertension, n": round(q["triple_burden_mid"].sum()),
            "Obesity + diabetes + hypertension %": round(100.0 * q["triple_burden_mid"].sum() / tot_ob, 1),
            "Obesity with diabetes and/or hypertension, n": round(q["obesity_complex_mid"].sum()),
            "Obesity with diabetes and/or hypertension %": round(100.0 * q["obesity_complex_mid"].sum() / tot_ob, 1),
        }
    )
    return pd.DataFrame(rows)


def build_panel_b(q: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in q.iterrows():
        rows.append(
            {
                "Age band (years)": r["Age Band"],
                "Adults with diabetes, n": round(r["any_diabetes_mid"]),
                "Diabetes with obesity and/or hypertension, n": round(r["diabetes_coupled_mid"]),
                "Diabetes coupling %": round(100.0 * r["diabetes_coupled_to_obesity_or_htn_rate"], 1),
                "Adults with hypertension, n": round(r["any_hypertension_mid"]),
                "Hypertension with obesity and/or diabetes, n": round(r["hypertension_coupled_mid"]),
                "Hypertension coupling %": round(100.0 * r["hypertension_coupled_to_obesity_or_diabetes_rate"], 1),
            }
        )
    tot_dm = q["any_diabetes_mid"].sum()
    tot_dm_c = q["diabetes_coupled_mid"].sum()
    tot_htn = q["any_hypertension_mid"].sum()
    tot_htn_c = q["hypertension_coupled_mid"].sum()
    rows.append(
        {
            "Age band (years)": "Total",
            "Adults with diabetes, n": round(tot_dm),
            "Diabetes with obesity and/or hypertension, n": round(tot_dm_c),
            "Diabetes coupling %": round(100.0 * tot_dm_c / tot_dm, 1),
            "Adults with hypertension, n": round(tot_htn),
            "Hypertension with obesity and/or diabetes, n": round(tot_htn_c),
            "Hypertension coupling %": round(100.0 * tot_htn_c / tot_htn, 1),
        }
    )
    return pd.DataFrame(rows)


def build_contrasts(q: pd.DataFrame, window_label: str) -> pd.DataFrame:
    scores = pd.Series(range(1, len(q) + 1), index=q.index)
    r50 = q[q["Age Band"].eq("50-54")].iloc[0]
    r70 = q[q["Age Band"].eq("70-74")].iloc[0]
    r80 = q[q["Age Band"].eq("80-85")].iloc[0]

    specs = [
        ("Any obesity (all adults)", "any_obesity_mid", "total_mid", [("80-85 vs 50-54", r80)]),
        ("Obesity only (adults with obesity)", "obesity_only_mid", "any_obesity_mid", [("80-85 vs 50-54", r80)]),
        (
            "Obesity + diabetes + hypertension (adults with obesity)",
            "triple_burden_mid",
            "any_obesity_mid",
            [("70-74 vs 50-54", r70), ("80-85 vs 50-54", r80)],
        ),
        (
            "Obesity with diabetes and/or hypertension (adults with obesity)",
            "obesity_complex_mid",
            "any_obesity_mid",
            [("70-74 vs 50-54", r70), ("80-85 vs 50-54", r80)],
        ),
        (
            "Diabetes with obesity and/or hypertension (adults with diabetes)",
            "diabetes_coupled_mid",
            "any_diabetes_mid",
            [("80-85 vs 50-54", r80)],
        ),
        (
            "Hypertension with obesity and/or diabetes (adults with hypertension)",
            "hypertension_coupled_mid",
            "any_hypertension_mid",
            [("80-85 vs 50-54", r80)],
        ),
    ]

    rows = []
    for outcome, s_col, d_col, contrasts in specs:
        trend = cochran_armitage_trend_test(q[s_col], q[d_col], scores)
        for contrast_lbl, r_age in contrasts:
            or_res = odds_ratio_test(r_age[s_col], r_age[d_col], r50[s_col], r50[d_col])
            rows.append(
                {
                    "Window": window_label,
                    "Outcome": outcome,
                    "Contrast": contrast_lbl,
                    "OR": round(or_res["odds_ratio"], 2),
                    "CI_low": round(or_res["odds_ratio_ci_low"], 2),
                    "CI_high": round(or_res["odds_ratio_ci_high"], 2),
                    "OR_z": round(or_res["z"], 2),
                    "OR_P": format_exact_p(or_res["z"]),
                    "Cochran_Armitage_z": round(trend["z"], 2),
                    "Cochran_Armitage_P": format_exact_p(trend["z"]),
                }
            )
    return pd.DataFrame(rows)


def suppression_audit(comorbidity_file: Path, years: list[int]) -> dict[str, float | int]:
    raw = pd.read_excel(comorbidity_file, sheet_name="Sheet1", dtype=object)
    raw["Year"] = pd.to_numeric(raw["Year"], errors="coerce").astype("Int64")
    raw["Age Band"] = raw["Age Band"].astype(str)
    sub = raw[raw["Year"].isin(years) & raw["Age Band"].isin(OLDER_AGE_BANDS)]

    total_imputed = 0.0
    total_obs = 0.0
    suppressed_cells = 0
    suppressed_totals = 0
    for _, row in sub.iterrows():
        exact_vals = [as_number(row[c]) for c in CONDITION_COLS]
        supp_flags = [is_suppressed(row[c]) for c in CONDITION_COLS]
        suppressed_cells += sum(supp_flags)
        tot_exact = as_number(row["Total"])
        if not is_suppressed(row["Total"]) and not pd.isna(tot_exact):
            exact_sum = sum(v for v in exact_vals if not pd.isna(v))
            residual = max(tot_exact - exact_sum, 0.0)
            if sum(supp_flags) > 0:
                total_imputed += min(SUPPRESSED_UPPER * sum(supp_flags), residual)
            total_obs += tot_exact
        else:
            suppressed_totals += 1
            total_imputed += SUPPRESSED_MIDPOINT
            total_obs += SUPPRESSED_MIDPOINT

    return {
        "records": len(sub),
        "unique_zips": int(sub["ZIP"].nunique()),
        "total_cells": len(sub) * len(CONDITION_COLS),
        "suppressed_cells": int(suppressed_cells),
        "suppressed_cell_pct": round(100.0 * suppressed_cells / (len(sub) * len(CONDITION_COLS)), 1),
        "suppressed_totals": int(suppressed_totals),
        "imputed_patient_years": round(total_imputed),
        "total_patient_years": round(total_obs),
        "imputed_pct": round(100.0 * total_imputed / total_obs, 1),
    }


def summarize_window(comorb: pd.DataFrame, years: list[int]) -> pd.DataFrame:
    sub = comorb[comorb["Year"].isin(years) & comorb["Age Band"].isin(OLDER_AGE_BANDS)]
    q = summarize_comorbidity(sub, ["Age Band"], BASE_METRICS)
    q = add_condition_coupling(q)
    q = add_risk_tiers(q)
    q["age_sort"] = q["Age Band"].map(age_sort_key)
    return q.sort_values("age_sort").drop(columns=["age_sort"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Supplementary Tables S1, S2, and 2024 sensitivity.")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=OUT / "supplementary_tables",
        help="Directory for generated CSV tables (default: analysis_outputs/supplementary_tables).",
    )
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    zip_map = zip_classification_map_from_bmi()
    comorb = prepare_comorbidity(zip_map)

    windows = {
        "S1_primary_2022_2024": PRIMARY_YEARS,
        "S2_sensitivity_2022_2025": [2022, 2023, 2024, 2025],
        "S3_sensitivity_2024_single_year": [2024],
    }

    contrast_frames = []
    for name, years in windows.items():
        q = summarize_window(comorb, years)
        panel_a = build_panel_a(q)
        panel_b = build_panel_b(q)
        contrasts = build_contrasts(q, name)
        panel_a.to_csv(args.out_dir / f"{name}_panel_a.csv", index=False)
        panel_b.to_csv(args.out_dir / f"{name}_panel_b.csv", index=False)
        contrast_frames.append(contrasts)

    all_contrasts = pd.concat(contrast_frames, ignore_index=True)
    all_contrasts.to_csv(args.out_dir / "all_windows_contrasts_and_trends.csv", index=False)

    audit = suppression_audit(COMORBIDITY_FILE, PRIMARY_YEARS)
    print("Primary 2022-2024 suppression audit:", audit)
    print("\nContrasts and Cochran-Armitage trend tests:")
    print(all_contrasts.to_string(index=False))


if __name__ == "__main__":
    main()
