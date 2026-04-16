"""
simulate_data.py
----------------
Generates synthetic weekly marketing data for the Hargreaves Lansdown MMM POC.

KPI        : Weekly new account openings (client acquisition proxy)
Channels   : paid_search, paid_social, display, email_crm, tv_brand, affiliates
Controls   : ISA season indicator, BoE base rate, market confidence index
Period     : 104 weeks (Jan 2023 to Dec 2024)
"""

from pathlib import Path
import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Ground truth adstock parameters
#   alpha : geometric decay rate (0 = instant decay, 1 = no decay)
#   lam   : logistic saturation rate
#   L     : saturation upper bound (unused in transform but kept for reference)
#   k     : saturation shape (unused in transform but kept for reference)
# ---------------------------------------------------------------------------
GROUND_TRUTH = {
    "paid_search": {"alpha": 0.30, "lam": 0.50, "L": 0.80, "k": 0.50},
    "paid_social": {"alpha": 0.45, "lam": 0.65, "L": 0.60, "k": 0.70},
    "display":     {"alpha": 0.60, "lam": 0.75, "L": 0.40, "k": 1.10},
    "email_crm":   {"alpha": 0.20, "lam": 0.40, "L": 0.70, "k": 0.40},
    "tv_brand":    {"alpha": 0.70, "lam": 0.85, "L": 0.50, "k": 1.40},
    "affiliates":  {"alpha": 0.25, "lam": 0.30, "L": 0.35, "k": 0.60},
}

# Channel contribution coefficients -- controls the magnitude of each channel's impact
BETAS = {
    "paid_search": 180.0,
    "paid_social": 120.0,
    "display":      60.0,
    "email_crm":   150.0,
    "tv_brand":    100.0,
    "affiliates":   80.0,
}

# Control variable coefficients
GAMMA_ISA  =  90.0   # ISA season lifts weekly account openings
GAMMA_BOE  = -40.0   # Higher base rate dampens investment activity
GAMMA_CONF =  30.0   # Higher market confidence lifts activity


# ---------------------------------------------------------------------------
# Internal helper functions
# ---------------------------------------------------------------------------

def _geometric_adstock(x: np.ndarray, alpha: float, l_max: int = 8) -> np.ndarray:
    """
    Apply geometric adstock transformation.

    Each week's value is a weighted sum of current and previous spend,
    where the weight decays geometrically at rate alpha.

    Parameters
    ----------
    x     : array of weekly spend values
    alpha : decay rate between 0 (instant) and 1 (no decay)
    l_max : maximum number of lag weeks to consider
    """
    n = len(x)
    result = np.zeros(n)
    for t in range(n):
        for lag in range(min(l_max + 1, t + 1)):
            result[t] += (alpha ** lag) * x[t - lag]
    return result


def _logistic_saturation(x: np.ndarray, lam: float) -> np.ndarray:
    """
    Apply logistic saturation transformation.

    Models diminishing returns -- early spend is more effective,
    additional spend yields progressively less incremental impact.

    Parameters
    ----------
    x   : array of adstocked spend values (already transformed)
    lam : saturation rate; higher = diminishing returns set in faster
    """
    return (1 - np.exp(-lam * x)) / (1 + np.exp(-lam * x))


def generate_spend(
    rng: np.random.Generator,
    n_weeks: int,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Generate realistic weekly spend patterns per channel.

    Design choices for HL context:
    - Paid Search is elevated year-round with a spike during ISA season
    - TV / Brand fires in quarterly bursts with heavier investment in ISA season
    - Email / CRM has low direct cost but high send volume
    - Display is steady and lower spend
    """
    week_of_year = dates.isocalendar().week.values.astype(float)

    # ISA season: weeks 1-17 of each calendar year (Jan to mid-April deadline)
    isa_mask = (week_of_year <= 17).astype(float)

    spends = {}

    # Paid Search: high base, ISA spike, low noise
    spends["paid_search"] = (
        80_000
        + isa_mask * 40_000
        + rng.normal(0, 5_000, n_weeks)
    ).clip(20_000)

    # Paid Social: moderate base, random campaign bursts, ISA uplift
    burst = (rng.uniform(0, 1, n_weeks) > 0.75).astype(float) * 30_000
    spends["paid_social"] = (
        40_000 + burst + isa_mask * 15_000 + rng.normal(0, 4_000, n_weeks)
    ).clip(5_000)

    # Display: steady lower spend throughout the year
    spends["display"] = (
        20_000 + rng.normal(0, 3_000, n_weeks)
    ).clip(5_000)

    # Email / CRM: very low direct cost, elevated during ISA season
    spends["email_crm"] = (
        8_000 + isa_mask * 5_000 + rng.normal(0, 1_000, n_weeks)
    ).clip(1_000)

    # TV / Brand: quarterly bursts, heavier in ISA season
    tv_base  = np.where(isa_mask, 120_000, 60_000)
    tv_burst = (rng.uniform(0, 1, n_weeks) > 0.8).astype(float) * 80_000
    spends["tv_brand"] = (
        tv_base + tv_burst + rng.normal(0, 8_000, n_weeks)
    ).clip(0)

    # Affiliates: steady, low noise
    spends["affiliates"] = (
        15_000 + rng.normal(0, 2_000, n_weeks)
    ).clip(2_000)

    return pd.DataFrame(spends)


def generate_controls(
    n_weeks: int,
    dates: pd.DatetimeIndex,
) -> pd.DataFrame:
    """
    Generate control variable time series.

    These are external factors that affect account openings independently
    of marketing activity. Including them prevents the model from
    misattributing their effects to media channels.
    """
    week_of_year = dates.isocalendar().week.values.astype(float)
    t = np.linspace(0, 1, n_weeks)

    # ISA season binary flag (1 = Jan to mid-April)
    isa_season = (week_of_year <= 17).astype(float)

    # BoE base rate: simulate a gradual cut cycle (high in 2023, declining in 2024)
    boe_rate = 5.25 - 1.5 * t + 0.15 * np.sin(2 * np.pi * t * 2)
    boe_rate = np.clip(boe_rate, 3.5, 5.5)

    # Market confidence index: standardised to [0, 1]
    market_conf = 0.55 + 0.2 * np.sin(2 * np.pi * t) + 0.05 * np.random.randn(n_weeks)
    market_conf = np.clip(market_conf, 0, 1)

    return pd.DataFrame({
        "isa_season":  isa_season,
        "boe_rate":    boe_rate,
        "market_conf": market_conf,
    })


# ---------------------------------------------------------------------------
# Main simulation function
# ---------------------------------------------------------------------------

def simulate(
    seed: int = 42,
    n_weeks: int = 104,
    start_date: str = "2023-01-02",
) -> dict:
    """
    Generate the full synthetic HL dataset with known ground truth.

    The CSV is saved to <repo_root>/data/hl_synthetic_weekly.csv
    automatically, regardless of where the repo lives on disk.

    Parameters
    ----------
    seed       : random seed for reproducibility
    n_weeks    : number of weeks to simulate (104 = 2 years)
    start_date : start date for the weekly time series

    Returns
    -------
    dict with keys:
        df           : full DataFrame with channels, controls, and KPI
        spend_df     : raw weekly spend by channel (GBP)
        control_df   : control variable time series
        contributions: dict of per-channel contribution arrays
        ground_truth : known parameter values used in simulation
        spend_max    : max spend per channel (used for scaling reference)
        base         : weekly base account openings (no media effect)
    """
    rng = np.random.default_rng(seed)
    np.random.seed(seed)

    channel_cols = list(GROUND_TRUTH.keys())
    dates        = pd.date_range(start_date, periods=n_weeks, freq="W-MON")

    # Generate spend and control data
    spend_df = generate_spend(rng, n_weeks, dates)
    ctrl_df  = generate_controls(n_weeks, dates)

    # Scale spend to [0, 1] range before applying adstock and saturation
    # This matches how pymc-marketing internally scales the data
    spend_max    = spend_df.max()
    spend_scaled = spend_df.copy()
    for col in channel_cols:
        spend_scaled[col] = spend_df[col] / spend_max[col]

    # Apply adstock then saturation to each channel
    contributions = {}
    for ch in channel_cols:
        gt         = GROUND_TRUTH[ch]
        adstocked  = _geometric_adstock(spend_scaled[ch].values, gt["alpha"], l_max=8)
        saturated  = _logistic_saturation(adstocked, gt["lam"])
        contributions[ch] = BETAS[ch] * saturated

    # Base sales: weekly baseline with gentle seasonal trend
    t    = np.arange(n_weeks)
    base = 400 + 30 * np.sin(2 * np.pi * t / 52) + rng.normal(0, 20, n_weeks)

    # Control variable contributions
    ctrl_contribution = (
        GAMMA_ISA  * ctrl_df["isa_season"].values
        + GAMMA_BOE  * (ctrl_df["boe_rate"].values    - ctrl_df["boe_rate"].mean())
        + GAMMA_CONF * (ctrl_df["market_conf"].values  - ctrl_df["market_conf"].mean())
    )

    # Total KPI: base + controls + all media contributions + noise
    media_total  = sum(contributions.values())
    noise        = rng.normal(0, 25, n_weeks)
    new_accounts = base + ctrl_contribution + media_total + noise
    new_accounts = np.clip(new_accounts, 50, None)

    # Assemble the full DataFrame
    df = pd.DataFrame({"date": dates})
    df["new_accounts"] = new_accounts.round().astype(int)
    for col in channel_cols:
        df[col] = spend_df[col].values
    df["isa_season"]  = ctrl_df["isa_season"].values
    df["boe_rate"]    = ctrl_df["boe_rate"].values
    df["market_conf"] = ctrl_df["market_conf"].values

    # ---------------------------------------------------------------------------
    # Save CSV using a path relative to this file's location
    # This works on any machine regardless of where the repo is cloned
    # ---------------------------------------------------------------------------
    repo_root = Path(__file__).resolve().parent.parent
    data_dir  = repo_root / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(data_dir / "hl_synthetic_weekly.csv", index=False)

    return {
        "df":            df,
        "spend_df":      spend_df,
        "control_df":    ctrl_df,
        "contributions": contributions,
        "ground_truth":  GROUND_TRUTH,
        "spend_max":     spend_max,
        "base":          base,
    }