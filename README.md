# Hargreaves Lansdown -- Marketing Mix Model Proof of Concept

**Author:** Terry Manu Hennah  
**Framework:** PyMC-Marketing v0.19.1 (Bayesian NUTS / MCMC)  
**Python:** 3.12  
**Status:** Proof of concept on synthetic data

> **Important:** All data in this repository is synthetic, generated with known ground truth
> parameters calibrated to be plausible for HL's marketing context. This is a methodology
> demonstration, not an analysis of real HL data.

---

## What This Repository Demonstrates

A complete end-to-end Bayesian Marketing Mix Model built specifically for a financial services
client acquisition context. The model answers the question that matters most at Hargreaves
Lansdown: **which marketing channels are genuinely driving new account openings, and where
should the next pound of budget go?**

### Key outputs

| Output | Description |
|---|---|
| Channel ROAS | Incremental new accounts per GBP 1,000 spend, with 94% credible intervals |
| Contribution decomposition | Weekly account openings decomposed by channel and base |
| Saturation curves | Diminishing returns curves per channel at current spend levels |
| Budget optimisation | ROAS-guided reallocation scenario vs current allocation |
| Parameter recovery | Posterior alpha estimates vs known ground truth (synthetic data validation) |

---

## Financial Services Design Choices

This model differs from a standard FMCG or e-commerce MMM in three important ways.

**KPI is new account openings, not revenue.** For HL the primary marketing objective
is client acquisition. Revenue per client is a downstream consequence of acquisition
quality, not a direct marketing output.

**Adstock l_max = 8 weeks throughout.** HL customers research investment products
over several weeks before opening an account. Standard FMCG adstock windows of 2-4
weeks would undercount the true carry-over effect of brand and awareness spend.

**Financial controls.** The model includes three HL-specific control variables:
- ISA season indicator (Jan to mid-April deadline creates an annual demand spike)
- Bank of England base rate (higher rates dampen discretionary investment propensity)
- Market confidence index (macro sentiment affects willingness to invest)

---

## Repository Structure

```
hl-mmm-poc/
├── data/
│   └── hl_synthetic_weekly.csv       104 weeks of synthetic data (2023-2024)
├── notebooks/
│   └── hl_mmm_pymc.ipynb             Main notebook -- all methodology documented
├── src/
│   ├── hl_theme.py                   HL brand colours and matplotlib theme
│   └── simulate_data.py              Synthetic data generator with ground truth
├── artefacts/
│   ├── figures/                      11 output figures (300 DPI)
│   └── model/                        Model summary CSV and ROAS JSON
├── docs/
│   └── framework_comparison.md       PyMC-Marketing vs Google Meridian comparison
├── requirements.txt
└── README.md
```

---

## Figures Generated

| Figure | Description |
|---|---|
| fig_01_kpi_timeseries.png | Weekly new account openings with ISA season shading |
| fig_02_spend_by_channel.png | Weekly media spend stacked area by channel |
| fig_03_correlation_matrix.png | Channel vs KPI correlation matrix |
| fig_04_trace_plots.png | MCMC trace plots -- adstock alpha convergence check |
| fig_05_posterior_predictive.png | Model fit vs observed KPI with 94% HDI |
| fig_06_contributions.png | Stacked channel contribution decomposition |
| fig_07_contribution_share.png | Average contribution share by channel (% of media-driven accounts) |
| fig_08_roas.png | Channel ROAS with 94% credible intervals |
| fig_09_saturation_curves.png | Saturation curves showing diminishing returns by channel |
| fig_10_budget_optimisation.png | Current vs ROAS-guided optimal budget allocation |
| fig_11_parameter_recovery.png | Posterior alpha recovery vs known ground truth |

---

## Model Specification

```python
from pymc_marketing.mmm import MMM, GeometricAdstock, LogisticSaturation
from pymc_marketing.prior import Prior

mmm = MMM(
    date_column="date",
    channel_columns=["paid_search", "paid_social", "display",
                     "email_crm", "tv_brand", "affiliates"],
    adstock=GeometricAdstock(
        l_max=8,
        priors={"alpha": Prior("Beta", alpha=3, beta=5)},
    ),
    saturation=LogisticSaturation(),
    control_columns=["isa_season", "boe_rate", "market_conf"],
)

mmm.fit(X, y, draws=1000, tune=500, chains=2,
        target_accept=0.90, random_seed=42)
```

**Adstock prior rationale:** `Beta(3, 5)` places prior mass on moderate decay (mean = 0.38).
The model learns per-channel alpha values during MCMC -- TV/Brand posteriors will skew higher
(slower decay), Email/CRM posteriors lower (faster decay). `l_max = 8` reflects the HL
consideration cycle.

---

## Convergence Summary

From the saved trace (2 chains x 1,000 draws, 500 tuning steps):

| Diagnostic | Value | Status |
|---|---|---|
| Max R-hat | 1.007 | PASS (< 1.01) |
| Min bulk ESS | 585 | PASS (> 400) |
| Divergences | 0 | PASS |

---

## Key Findings (Synthetic Data)

**ROAS ranking (new accounts per GBP 1,000 spend):**  
Display (1.60) > Affiliates (1.40) > Email/CRM (1.34) > Paid Social (0.67) > Paid Search (0.48) > TV/Brand (0.10)

Note: Wide credible intervals on ROAS reflect genuine uncertainty in the posterior given
100 weeks of data and 6 correlated channels. More data, geo-level disaggregation, and
lift test calibration would tighten these estimates.

**Contribution shares:**  
Paid Search (28.9%) > Paid Social (22.4%) > Display (20.7%) > Affiliates (13.5%) > Email/CRM (8.3%) > TV/Brand (6.2%)

**Budget reallocation signal:**  
ROAS analysis suggests shifting budget from TV/Brand and Paid Search toward Display
and Affiliates. However, these findings should be validated with geo-split holdout
experiments before acting on them.

---

## Why Not Meridian?

Google Meridian requires GPU infrastructure (16GB RAM minimum) and Python 3.11-3.13.
For a CPU-based POC, PyMC-Marketing is the practical choice. See
`docs/framework_comparison.md` for a full comparison and recommended migration path.

---

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter lab
```

Open `notebooks/hl_mmm_pymc.ipynb` and run all cells.

---

## References

- Jin, Yuxue et al. (2017). *Bayesian methods for media mix modeling with carryover and shape effects.* Google Research.
- PyMC-Marketing documentation: https://www.pymc-marketing.io
- McElreath, R. (2020). *Statistical Rethinking.* CRC Press.
