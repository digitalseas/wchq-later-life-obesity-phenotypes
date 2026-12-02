# Later-Life Obesity Phenotypes in Wisconsin (WCHQ) — Analysis Code

Analysis scripts supporting the manuscript:

> **Declining prevalence, rising complexity: later-life obesity phenotypes and implications for community chronic disease surveillance and prevention**
> Robert Frediani, Jake Luo, Jennifer T. Fink, Delaney Stelsel

## Data Availability

**No WCHQ raw data or derived ZIP-level datasets are hosted in this repository.** The underlying aggregate comorbidity and BMI workbooks were obtained from the Wisconsin Collaborative for Healthcare Quality (WCHQ) under a data-sharing agreement and cannot be redistributed publicly. Qualified researchers may request access directly from WCHQ.

## Repository Contents

| File | Description |
| --- | --- |
| `publishable_analysis.py` | Core data-loading pipeline, WCHQ small-cell suppression residual-allocation imputation (`derive_metric_for_row`), Cochran–Armitage trend test implementation, and full exploratory/geographic analysis pipeline. |
| `rob_top_questions_analysis.py` | Primary manuscript statistical analysis: condition coupling (Q1), age-related obesity phenotype shift (Q2), age × ZIP-classification risk tiers (Q3), and Woolf log-scale odds ratios with 95% confidence intervals. |
| `reproduce_supplementary_tables.py` | Standalone script reproducing Supplementary Table S1 (2022–2024 primary pooled counts), Supplementary Table S2 (2022–2025 sensitivity analysis including incomplete 2025 data), and the 2024 single-year sensitivity analysis (unique patients within a calendar year), plus suppression audit counts. |
| `requirements.txt` | Exact Python package versions used for the manuscript analysis. |

## Statistical Methods Summary

- **Small-cell suppression handling:** WCHQ suppresses cells with fewer than 10 patients. For each ZIP code × age band × year record with an unsuppressed record total, the difference between the reported record total and the sum of unsuppressed condition cells is distributed equally across suppressed cells (capped at 10 per cell; the cap was never reached in 2022–2025). Where the record total itself is suppressed, a total of 5 (midpoint of 1–9) is distributed equally across suppressed cells.
- **Odds ratios & 95% CIs:** Woolf (log-scale) 95% confidence intervals (`exp(log(OR) ± 1.96 × SE)`) with two-sided α = 0.05.
- **Trend tests:** Two-sided Cochran–Armitage test for linear trend using equally spaced scores (1–7) across the seven 5-year age bands (50–54 through 80–85 years), without continuity correction.
- **Primary window vs. sensitivity analyses:** Primary analyses pool 2022–2024 patient-years; 2025 is excluded from primary estimates due to incomplete reporting volume (−23.7% fewer ZIP × age-band records and −18.1% fewer patient-years vs. 2024 among adults aged 50–85) and evaluated in Supplementary Table S2. A single-year sensitivity check (2024 alone) is also implemented in `reproduce_supplementary_tables.py`.

## Software Environment

Analyses for the manuscript were run using:
- Python **3.10.11**
- `pandas` **2.3.3**
- `numpy` **2.2.6**
- `openpyxl` **3.1.5**
- Python standard library `math` (`erfc`, `log`, `exp`, `sqrt`)

## Reproduction Instructions

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Place the two WCHQ Excel workbooks obtained under a WCHQ data-sharing agreement into the repository root:
   - `WCHQ Obesity Data (4) (1).xlsx`
   - `WCHQ Obesity Data by ZIP (1).xlsx`
3. Run the primary analysis and supplementary table reproduction scripts:
   ```bash
   python rob_top_questions_analysis.py
   python reproduce_supplementary_tables.py
   ```
   Outputs are written locally to `analysis_outputs/` (excluded from version control via `.gitignore`).

## License

Code is released under the MIT License (see `LICENSE`).
