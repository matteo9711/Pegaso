
"""
Agri Simulation Engine
----------------------
Simulates environmental and production data for primary sector use-cases.

Features
- Environmental simulator: temperature, humidity, precipitation with seasonality and weather regimes
- Production simulator: growth and yield influenced by environmental drivers
- Randomized yet reproducible using a seed
- Vectorized with NumPy/Pandas for performance
- Ready for dashboard ingestion (CSV/Parquet)

Dependencies: numpy, pandas
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional
import numpy as np
import pandas as pd

# -----------------------------
# Utility
# -----------------------------

def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)

def _date_index(start: str, end: str, freq: str = "D") -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq=freq, inclusive="both")

# -----------------------------
# Config dataclasses
# -----------------------------

@dataclass
class EnvParams:
    """Environmental base parameters for a (region, crop) or location."""
    base_temp: float = 14.0         # mean annual temperature (°C)
    temp_amp: float = 12.0          # amplitude of seasonal cycle (°C)
    temp_daily_noise: float = 2.5   # day-to-day temperature noise (°C sd)
    base_hum: float = 65.0          # mean relative humidity (%)
    hum_temp_slope: float = -1.2    # %RH change per +1°C (inverse relation)
    hum_noise: float = 6.0          # residual humidity noise (% sd)
    base_prcp_lambda: float = 0.18  # baseline daily precip occurrence (Poisson rate)
    prcp_season_amp: float = 0.10   # seasonality factor on lambda (unitless)
    prcp_amount_scale: float = 6.0  # mean precip amount on wet days (mm)
    prcp_amount_cv: float = 0.7     # coefficient of variation for amounts
    regime_p_stay_dry: float = 0.78 # Markov prob to remain in "dry" regime
    regime_p_stay_wet: float = 0.72 # Markov prob to remain in "wet" regime

@dataclass
class CropParams:
    """Crop agronomic parameters for production simulation."""
    base_yield_t_ha: float = 7.0        # baseline attainable yield (t/ha)
    gdd_base_temp: float = 5.0          # base temp for GDD calculation (°C)
    gdd_target: float = 1600.0          # GDD to physiological maturity
    water_opt_mm: float = 480.0         # seasonal water optimum (mm)
    water_stress_sens: float = 0.35     # yield penalty per relative water deficit
    heat_stress_thresh: float = 32.0    # daily Tmax beyond which stress accrues
    heat_stress_penalty: float = 0.012  # penalty per degree above threshold per day
    area_ha_mean: float = 8.0           # mean field size (ha)
    area_ha_cv: float = 0.3             # coefficient of variation of field size

# -----------------------------
# Environmental simulation
# -----------------------------

def simulate_environment(
    start: str,
    end: str,
    freq: str = "D",
    seed: Optional[int] = 42,
    params: Optional[EnvParams] = None,
    region: str = "Region-A"
) -> pd.DataFrame:
    """
    Simulate environmental time series with seasonality and regime switching.
    
    Returns a DataFrame with columns:
    ['date','region','t_mean','t_min','t_max','rh','prcp_mm','is_wet']
    """
    P = params or EnvParams()
    idx = _date_index(start, end, freq)
    n = len(idx)
    rng = _rng(seed)

    # Seasonal temperature (sinusoidal)
    t_season = P.base_temp + P.temp_amp * np.sin(2 * np.pi * (idx.dayofyear / 365.25 - 0.25))
    t_noise = rng.normal(0, P.temp_daily_noise, n)
    t_mean = t_season + t_noise

    # Construct min/max with diurnal amplitude varying with season
    diurnal_amp = 6.0 + 2.0 * np.sin(2 * np.pi * (idx.dayofyear / 365.25))  # 4–8°C
    t_min = t_mean - diurnal_amp * 0.6
    t_max = t_mean + diurnal_amp * 0.4

    # Humidity inversely related to temperature + noise
    rh = P.base_hum + P.hum_temp_slope * (t_mean - P.base_temp) + rng.normal(0, P.hum_noise, n)
    rh = np.clip(rh, 15, 100)

    # Weather regime (dry/wet) Markov chain to create persistence
    regimes = np.zeros(n, dtype=int)  # 0=dry, 1=wet
    regimes[0] = 0 if rng.random() < 0.6 else 1
    for i in range(1, n):
        if regimes[i-1] == 0:
            regimes[i] = 0 if rng.random() < P.regime_p_stay_dry else 1
        else:
            regimes[i] = 1 if rng.random() < P.regime_p_stay_wet else 0

    # Precipitation occurrence via Poisson with seasonal modulation
    lam_base = P.base_prcp_lambda * (1 + P.prcp_season_amp * np.sin(2*np.pi*(idx.dayofyear/365.25 + 0.1)))
    lam = lam_base * np.where(regimes==1, 1.8, 0.6)
    events = rng.poisson(lam)  # 0,1,2... events/day
    is_wet = (events > 0).astype(int)

    # Precip amount on wet days: Gamma via mean and CV
    k = (1 / (P.prcp_amount_cv**2))
    theta = P.prcp_amount_scale / k  # mean = k*theta
    prcp_mm = np.where(is_wet==1, rng.gamma(k, theta, n), 0.0)

    df = pd.DataFrame({
        "date": idx,
        "region": region,
        "t_mean": np.asarray(t_mean).round(2),
        "t_min": np.asarray(t_min).round(2),
        "t_max": np.asarray(t_max).round(2),
        "rh": np.asarray(rh).round(1),
        "prcp_mm": np.asarray(prcp_mm).round(1),
        "is_wet": is_wet
    })
    return df

# -----------------------------
# Production simulation
# -----------------------------

def _gdd_daily(tmin: np.ndarray, tmax: np.ndarray, base: float) -> np.ndarray:
    tmean = (tmin + tmax) / 2.0
    gdd = np.maximum(0.0, tmean - base)
    return gdd

def _heat_stress_penalty(tmax: np.ndarray, thresh: float, penalty: float) -> np.ndarray:
    exceed = np.maximum(0.0, tmax - thresh)
    return exceed * penalty

def simulate_production(
    env_df: pd.DataFrame,
    crops: List[str] = ("Grano", "Mais", "Orzo"),
    seed: Optional[int] = 123,
    crop_params: Optional[Dict[str, CropParams]] = None,
    n_fields: int = 12,
    region: str = "Region-A"
) -> pd.DataFrame:
    """
    Simulate production outcomes (growth duration, yield, cost/unit proxy)
    influenced by environmental variables.
    
    Returns a DataFrame with columns:
    ['date','region','field_id','crop','area_ha','gdd_cum','water_cum_mm','yield_t','yield_t_ha']
    """
    rng = _rng(seed)
    env = env_df.copy().reset_index(drop=True)

    # Assign fields and crops
    fields = [f"F{str(i+1).zfill(3)}" for i in range(n_fields)]
    crop_list = list(crops)
    if crop_params is None:
        crop_params = {c: CropParams() for c in crop_list}

    # Precompute per-crop seasonal stats from env
    out_rows = []
    for f in fields:
        c = rng.choice(crop_list)
        P = crop_params[c]

        # Field area sampled lognormally by CV
        area_mu = np.log(P.area_ha_mean) - 0.5*np.log(1+P.area_ha_cv**2)
        area_sigma = np.sqrt(np.log(1+P.area_ha_cv**2))
        area_ha = float(np.exp(rng.normal(area_mu, area_sigma)))

        # Compute per-day drivers
        gdd_d = _gdd_daily(env["t_min"].to_numpy(), env["t_max"].to_numpy(), P.gdd_base_temp)
        gdd_cum = np.cumsum(gdd_d)

        # Determine harvest day when GDD reaches target (fallback to last day)
        harvest_idx = int(np.searchsorted(gdd_cum, P.gdd_target, side="left"))
        harvest_idx = min(harvest_idx, len(env)-1)
        season_slice = slice(0, harvest_idx+1)

        # Water accumulation: precip during season (simple bucket)
        water_cum = env.loc[season_slice, "prcp_mm"].sum()

        # Heat stress accumulation across season
        heat_pen = _heat_stress_penalty(env.loc[season_slice, "t_max"].to_numpy(),
                                        P.heat_stress_thresh, P.heat_stress_penalty).sum()

        # Yield model: baseline * f(water) * f(heat) with small noise
        water_ratio = min(1.2, max(0.0, water_cum / P.water_opt_mm))  # cap small bonus if slightly above optimum
        water_factor = 1.0 - P.water_stress_sens * max(0.0, 1.0 - water_ratio)
        heat_factor = max(0.7, 1.0 - heat_pen)  # cap minimum due to heat stress

        # Random agronomic noise
        y_noise = rng.normal(0, 0.3)
        yield_t_ha = max(0.1, P.base_yield_t_ha * water_factor * heat_factor + y_noise)

        # Total tonnage
        yield_t = yield_t_ha * area_ha

        # Build per-day rows until harvest for dashboard timeline
        df_daily = env.loc[season_slice, ["date", "t_min", "t_max", "t_mean", "rh", "prcp_mm"]].copy()
        df_daily["region"] = region
        df_daily["field_id"] = f
        df_daily["crop"] = c
        df_daily["area_ha"] = area_ha
        df_daily["gdd_daily"] = gdd_d[:len(df_daily)]
        df_daily["gdd_cum"] = np.cumsum(df_daily["gdd_daily"].to_numpy())
        df_daily["water_cum_mm"] = env.loc[season_slice, "prcp_mm"].cumsum().to_numpy()
        df_daily["harvest"] = (df_daily.index == df_daily.index.max()).astype(int)
        df_daily["yield_t_ha_final"] = yield_t_ha if df_daily["harvest"].iat[-1] == 1 else np.nan
        df_daily["yield_t_final"] = yield_t if df_daily["harvest"].iat[-1] == 1 else np.nan

        out_rows.append(df_daily)

    prod_df = pd.concat(out_rows, ignore_index=True)
    # Round some columns for neatness
    prod_df["area_ha"] = prod_df["area_ha"].round(2)
    for col in ["gdd_daily","gdd_cum","water_cum_mm","yield_t_ha_final","yield_t_final"]:
        if col in prod_df:
            prod_df[col] = prod_df[col].round(2)

    return prod_df

# -----------------------------
# Convenience wrapper
# -----------------------------

def run_simulation(
    start: str = "2024-01-01",
    end: str = "2024-12-31",
    region: str = "Region-A",
    seed_env: Optional[int] = 42,
    seed_prod: Optional[int] = 123,
    n_fields: int = 12
) -> Dict[str, pd.DataFrame]:
    """Run environment + production simulation and return both frames."""
    env = simulate_environment(start=start, end=end, region=region, seed=seed_env)
    prod = simulate_production(env_df=env, seed=seed_prod, n_fields=n_fields, region=region)
    return {"environment": env, "production": prod}

if __name__ == "__main__":
    # Quick demo writing CSVs
    frames = run_simulation(start="2024-03-01", end="2024-10-31", region="Region-Demo", n_fields=10)
    frames["environment"].to_csv("environment_demo.csv", index=False)
    frames["production"].to_csv("production_demo.csv", index=False)
    print("Wrote environment_demo.csv and production_demo.csv")
