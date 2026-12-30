"""
================================================================================
SCRIPT 10 - UNITS, DERIVED VARIABLES AND PHENOLOGICAL WINDOWS
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT THIS DOES
Turns the raw ERA5-Land monthly extraction into agronomically meaningful
predictors: converts units, derives vapour pressure deficit, root-zone soil
water, growing degree days, a heat-stress excess and the evaporative stress
ratio, then folds the eight months into four phenological windows.

WHY WINDOWS RATHER THAN RAW MONTHS
The hypotheses are about WHEN information matters, not about calendar months.
Four windows keep the feature set small enough for honest validation on thirty
seasons, while still separating the question the study exists to answer:
whether soil moisture carries its information before sowing (stored water) or
during grain filling (depletion and stress).

  W1 pre-sowing   Sep + Oct   water left in the profile when the monsoon ends
  W2 vegetative   Nov + Dec   establishment and canopy growth
  W3 reproductive Jan + Feb   flowering and pod or grain set - most sensitive
  W4 maturity     Mar + Apr   grain filling, terminal heat and drought

HONEST LIMITATION, TO BE STATED IN METHODS
Growing degree days and heat-stress excess are normally accumulated from daily
data. Here they are approximated from monthly means, which understates
day-to-day extremes. They are treated as relative indices across districts and
seasons, not as absolute physiological quantities.

Input   : data/processed/era5_monthly_district.csv
Outputs : data/processed/features_climate_monthly.csv
          data/processed/features_climate_windows.csv
          outputs/tables/T10_*.csv
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F_IN = ROOT / "data" / "processed" / "era5_monthly_district.csv"
DIR_PROC = ROOT / "data" / "processed"
DIR_TAB = ROOT / "outputs" / "tables"
for d in (DIR_PROC, DIR_TAB):
    d.mkdir(parents=True, exist_ok=True)

MONTHS = ["sep", "oct", "nov", "dec", "jan", "feb", "mar", "apr"]
DAYS = {"sep": 30, "oct": 31, "nov": 30, "dec": 31,
        "jan": 31, "feb": 28.25, "mar": 31, "apr": 30}

WINDOWS = {"w1_presow": ["sep", "oct"],
           "w2_veg": ["nov", "dec"],
           "w3_repro": ["jan", "feb"],
           "w4_matur": ["mar", "apr"]}

T_BASE = 5.0            # base temperature for rabi cereals and pulses, degC
T_HEAT = 30.0           # above this, heat stress accumulates during grain fill

# ERA5-Land soil layer thicknesses in cm: 0-7, 7-28, 28-100, 100-289
LAYER_CM = {1: 7.0, 2: 21.0, 3: 72.0, 4: 189.0}
ROOTZONE = [1, 2, 3]    # 0-100 cm, the depth chickpea and wheat actually use

ID_COLS = ["district_id", "state", "icrisat_district", "adm2_code",
           "year", "rabi_season"]


def banner(t):
    print("\n" + "=" * 86)
    print(t)
    print("=" * 86)


def svp(t_c):
    """Saturation vapour pressure (kPa) from temperature in degC (Tetens)."""
    return 0.6108 * np.exp(17.27 * t_c / (t_c + 237.3))


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")
if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 09 first.")

raw = pd.read_csv(F_IN)
print(f"rows {len(raw)}   columns {raw.shape[1]}   "
      f"districts {raw.district_id.nunique()}   seasons {raw.rabi_season.nunique()}")

out = raw[ID_COLS].copy()

# ===================================================== 2. UNITS & DERIVED =====
banner("STEP 2 | UNIT CONVERSION AND DERIVED VARIABLES")

derived_log = []
new = {}
for m in MONTHS:
    g = lambda b: raw.get(f"{m}_{b}")

    tmean = g("temperature_2m") - 273.15
    tmax = g("temperature_2m_max") - 273.15
    tmin = g("temperature_2m_min") - 273.15
    tdew = g("dewpoint_temperature_2m") - 273.15
    new[f"{m}_tmean_c"] = tmean
    new[f"{m}_tmax_c"] = tmax
    new[f"{m}_tmin_c"] = tmin
    new[f"{m}_trange_c"] = tmax - tmin

    # Precipitation: ERA5-Land accumulations are in metres of water equivalent.
    precip = g("total_precipitation_sum") * 1000.0
    new[f"{m}_precip_mm"] = precip

    # Vapour pressure deficit. The mean-temperature version describes the
    # average day; the max-temperature version approximates the afternoon
    # demand the crop actually experiences, which is what drives stress.
    ea = svp(tdew)
    new[f"{m}_vpd_mean_kpa"] = (svp(tmean) - ea).clip(lower=0)
    new[f"{m}_vpd_max_kpa"] = (svp(tmax) - ea).clip(lower=0)
    new[f"{m}_rh_pct"] = (100 * ea / svp(tmean)).clip(0, 100)

    # Radiation: J/m2 accumulated over the month -> MJ/m2/day
    new[f"{m}_srad_mj_day"] = g("surface_solar_radiation_downwards_sum") / 1e6 / DAYS[m]

    # Evaporation: ERA5 uses a downward-positive convention, so evaporation
    # arrives negative. Magnitudes are used, in mm.
    aet = g("total_evaporation_sum").abs() * 1000.0
    pet = g("potential_evaporation_sum").abs() * 1000.0
    new[f"{m}_aet_mm"] = aet
    new[f"{m}_pet_mm"] = pet
    new[f"{m}_esr"] = (aet / pet.replace(0, np.nan)).clip(0, 1.5)
    new[f"{m}_water_deficit_mm"] = pet - precip

    # Soil water, and a thickness-weighted root-zone mean over 0-100 cm.
    num, den = 0.0, 0.0
    for L in [1, 2, 3, 4]:
        col = g(f"volumetric_soil_water_layer_{L}")
        if col is None:
            continue
        new[f"{m}_swvl{L}"] = col
        if L in ROOTZONE:
            num = num + col * LAYER_CM[L]
            den += LAYER_CM[L]
    if den:
        new[f"{m}_sm_rootzone"] = num / den

    # Thermal indices, approximated from monthly means (see header note).
    new[f"{m}_gdd"] = np.maximum(tmean - T_BASE, 0) * DAYS[m]
    new[f"{m}_heat_excess"] = np.maximum(tmax - T_HEAT, 0) * DAYS[m]

    derived_log.append(m)

out = pd.concat([out, pd.DataFrame(new, index=out.index)], axis=1)

print(f"processed months : {', '.join(derived_log)}")
print(f"derived columns  : {out.shape[1] - len(ID_COLS)}")
print("\nper month: tmean tmax tmin trange precip vpd_mean vpd_max rh srad")
print("           aet pet esr water_deficit swvl1-4 sm_rootzone gdd heat_excess")

# ======================================================= 3. WINDOWS ==========
banner("STEP 3 | AGGREGATE TO PHENOLOGICAL WINDOWS")

MEAN_VARS = ["tmean_c", "tmax_c", "tmin_c", "trange_c", "vpd_mean_kpa",
             "vpd_max_kpa", "rh_pct", "srad_mj_day", "esr",
             "sm_rootzone", "swvl1", "swvl2", "swvl3", "swvl4"]
SUM_VARS = ["precip_mm", "aet_mm", "pet_mm", "water_deficit_mm", "gdd", "heat_excess"]

win = raw[ID_COLS].copy()
wnew = {}
for wname, months in WINDOWS.items():
    made = 0
    for v in MEAN_VARS:
        cols = [f"{m}_{v}" for m in months if f"{m}_{v}" in out.columns]
        if cols:
            wnew[f"{wname}_{v}"] = out[cols].mean(axis=1)
            made += 1
    for v in SUM_VARS:
        cols = [f"{m}_{v}" for m in months if f"{m}_{v}" in out.columns]
        if cols:
            wnew[f"{wname}_{v}"] = out[cols].sum(axis=1)
            made += 1
    print(f"  {wname:12s} {' + '.join(months):10s} -> {made} variables")

# Whole-season summaries, plus the depletion term the design turns on.
for v in MEAN_VARS:
    cols = [f"{m}_{v}" for m in MONTHS if f"{m}_{v}" in out.columns]
    if cols:
        wnew[f"season_{v}"] = out[cols].mean(axis=1)
for v in SUM_VARS:
    cols = [f"{m}_{v}" for m in MONTHS if f"{m}_{v}" in out.columns]
    if cols:
        wnew[f"season_{v}"] = out[cols].sum(axis=1)

win = pd.concat([win, pd.DataFrame(wnew, index=win.index)], axis=1)

if "w1_presow_sm_rootzone" in win and "w4_matur_sm_rootzone" in win:
    win["sm_depletion"] = win.w1_presow_sm_rootzone - win.w4_matur_sm_rootzone
    win["sm_depletion_frac"] = win.sm_depletion / win.w1_presow_sm_rootzone
    print("\nadded sm_depletion and sm_depletion_frac (pre-sowing minus maturity)")
    print("  In a stored-moisture system this is the water the crop actually")
    print("  drew down, which is closer to the mechanism than any single month.")

print(f"\nwindow feature matrix : {win.shape[0]} rows x {win.shape[1]} columns")

# ====================================================== 4. SANITY CHECKS =====
banner("STEP 4 | SANITY CHECKS")

checks = [
    ("w3_repro_tmean_c", 5, 30, "degC, Jan-Feb mean"),
    ("w4_matur_tmax_c", 15, 45, "degC, Mar-Apr max"),
    ("season_precip_mm", 0, 2000, "mm, Sep-Apr total"),
    ("w3_repro_vpd_max_kpa", 0, 8, "kPa"),
    ("w1_presow_sm_rootzone", 0.02, 0.60, "m3/m3"),
    ("season_esr", 0, 1.5, "ratio"),
]
flagged = []
for col, lo, hi, unit in checks:
    if col not in win.columns:
        continue
    s = win[col].dropna()
    n_out = int(((s < lo) | (s > hi)).sum())
    status = "OK " if n_out == 0 else "!! "
    print(f"{status}{col:26s} {s.min():8.2f} .. {s.max():8.2f}  "
          f"({unit}); outside [{lo}, {hi}]: {n_out}")
    if n_out:
        flagged.append(col)

banner("STEP 5 | COLD AND HIGH-ALTITUDE DISTRICTS")
print("Script 09 reported a January minimum near 261 K (about -12 degC), which")
print("is a Himalayan district rather than a plains cropping system. These are")
print("legitimate records but a different agro-ecology, so they are identified")
print("here rather than left to distort the conditional analysis later.\n")

if "w3_repro_tmean_c" in win.columns:
    cold = (win.groupby(["state", "icrisat_district"])["w3_repro_tmean_c"]
            .mean().sort_values())
    print("coldest 12 districts by mean Jan-Feb temperature (degC):")
    print(cold.head(12).round(1).to_string())
    n_cold = int((cold < 10).sum())
    print(f"\ndistricts below 10 degC in the reproductive window: {n_cold}")
    print("Flagged only. Whether to exclude them is a modelling decision taken")
    print("before results are seen, and recorded in the design log either way.")
    cold.reset_index().to_csv(DIR_TAB / "T10_district_temperature.csv", index=False)

# =========================================================== 5. EXPORT =======
banner("STEP 6 | EXPORT")

f_month = DIR_PROC / "features_climate_monthly.csv"
f_win = DIR_PROC / "features_climate_windows.csv"
out.to_csv(f_month, index=False)
win.to_csv(f_win, index=False)

print(f"monthly : {f_month}   ({out.shape[0]} x {out.shape[1]})")
print(f"windows : {f_win}   ({win.shape[0]} x {win.shape[1]})")

feat = [c for c in win.columns if c not in ID_COLS]
summary = win[feat].describe().T[["mean", "std", "min", "max"]].round(3)
summary["pct_missing"] = (100 * win[feat].isna().mean()).round(2)
summary.to_csv(DIR_TAB / "T10_feature_summary.csv")
print(f"summary : {DIR_TAB / 'T10_feature_summary.csv'}   ({len(feat)} features)")

print("\nkey features, mean +/- sd:")
show = [c for c in ["w1_presow_sm_rootzone", "w3_repro_sm_rootzone",
                    "sm_depletion", "season_precip_mm", "w3_repro_tmean_c",
                    "w4_matur_heat_excess", "season_esr"] if c in win.columns]
for c in show:
    print(f"  {c:26s} {win[c].mean():9.3f} +/- {win[c].std():.3f}")

banner("SCRIPT 10 COMPLETE")
print("Done.")
