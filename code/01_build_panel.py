"""
================================================================================
SCRIPT 01 (v2) - BUILD ANALYSIS PANEL  [multi-state, multi-crop]
Project : Conditional value of satellite soil moisture for crop yield prediction

Purpose : Load the ICRISAT district-level file, handle its missing-value
          sentinels correctly, screen implausible records, build the analysis
          panel, and define the target under FIVE detrending specifications.

CRITICAL - SENTINEL CODES
The ICRISAT export uses -1 to mean "not reported" and 0 to mean "crop not
grown / no area". Neither is a real yield. Treating them as numbers would
collapse district means, destroy trend fits and invent thousands of fake
crop-failure events. They are converted to NaN before anything else happens.

CRITICAL - IMPLAUSIBLE VALUES
The raw file also contains agronomically impossible district averages (e.g.
wheat above 30 t/ha). These are screened against per-crop physiological
ceilings and floors, and the number removed is reported, never hidden.

Outputs : data/processed/panel_v2.csv
          outputs/tables/T01*.csv
          outputs/figures/F01*.png
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ CONFIG ---
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

# Target crop and negative control come first; the rest build the
# irrigation-dependence gradient used to test H2a.
CROPS = ["CHICKPEA", "WHEAT", "RABI SORGHUM", "BARLEY",
         "LINSEED", "SAFFLOWER", "RAPESEED AND MUSTARD"]
PRIMARY = "CHICKPEA"
CONTROL = "WHEAT"

SENTINELS = [-1]                 # ICRISAT "not reported" code
START_YEAR = 1990
MIN_AREA_1000HA = 5.0            # a district-year must have >= 5000 ha of the crop
MIN_YEAR_COVERAGE = 0.70         # and must meet that in >= 70% of seasons
MIN_YEARS_FOR_TREND = 15         # a district needs this many seasons to detrend

# Physiological ceilings for DISTRICT-MEAN yields (kg/ha). Generous but finite.
YIELD_CEILING = {"CHICKPEA": 3000, "WHEAT": 7000, "RABI SORGHUM": 3000,
                 "BARLEY": 6000, "LINSEED": 2500, "SAFFLOWER": 2500,
                 "RAPESEED AND MUSTARD": 3000}
YIELD_FLOOR = 50                 # below this a district average is a data error

SPLINE_SMOOTH_FACTOR = 0.60
MA_WINDOW = 7

DIR_PROC = ROOT / "data" / "processed"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_FIG = ROOT / "outputs" / "figures"
for d in (DIR_PROC, DIR_TAB, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)


def banner(text):
    print("\n" + "=" * 86)
    print(text)
    print("=" * 86)


def sniff_sep(path):
    with open(path, "r", encoding="utf-8-sig", errors="replace") as fh:
        first = fh.readline()
    counts = {s: first.count(s) for s in [";", ",", "\t", "|"]}
    return max(counts, key=counts.get)


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")

files = sorted(RAW_DIR.glob("*.csv")) + sorted(RAW_DIR.glob("*.CSV"))
files = list({str(p.resolve()).lower(): p for p in files}.values())
if not files:
    raise FileNotFoundError(f"No CSV in {RAW_DIR}")
RAW_FILE = max(files, key=lambda p: p.stat().st_size)
SEP = sniff_sep(RAW_FILE)

raw = pd.read_csv(RAW_FILE, sep=SEP, encoding="utf-8-sig", low_memory=False)
raw.columns = [str(c).strip() for c in raw.columns]

print(f"file      : {RAW_FILE.name}  (sep '{SEP}')")
print(f"shape     : {raw.shape[0]} rows x {raw.shape[1]} cols")
print(f"years     : {raw['Year'].min()} - {raw['Year'].max()} ({raw['Year'].nunique()} distinct)")
print(f"states    : {raw['State Name'].nunique()}")
print(f"districts : {raw['Dist Name'].nunique()}")

gaps = sorted(set(range(int(raw.Year.min()), int(raw.Year.max()) + 1)) - set(raw.Year.unique()))
if gaps:
    raise ValueError(f"Year gaps present: {gaps}. Re-download with 'All Years'.")
print("year gaps : NONE")

# District names repeat across states, so the unique key is state + district.
raw["district_id"] = raw["State Name"].astype(str) + " | " + raw["Dist Name"].astype(str)
print(f"unique district_id : {raw['district_id'].nunique()}")

# ==================================================== 2. SENTINEL HANDLING ====
banner("STEP 2 | SENTINEL HANDLING  (-1 = not reported, 0 = not grown)")

sent_rows = []
for crop in CROPS:
    a_col, p_col, y_col = (f"{crop} AREA (1000 ha)",
                           f"{crop} PRODUCTION (1000 tons)",
                           f"{crop} YIELD (Kg per ha)")
    if y_col not in raw.columns:
        print(f"  !! {crop}: columns absent, skipped")
        continue
    a = pd.to_numeric(raw[a_col], errors="coerce")
    p = pd.to_numeric(raw[p_col], errors="coerce")
    y = pd.to_numeric(raw[y_col], errors="coerce")

    n_sent = int(y.isin(SENTINELS).sum())
    n_zero = int((y == 0).sum())

    # -1 anywhere -> not reported. Zero area -> crop not grown that season.
    mask_missing = y.isin(SENTINELS) | a.isin(SENTINELS) | p.isin(SENTINELS)
    mask_notgrown = (a <= 0) | (y == 0)
    y = y.mask(mask_missing | mask_notgrown)
    a = a.mask(mask_missing | (a <= 0))
    p = p.mask(mask_missing | (p < 0))

    raw[a_col], raw[p_col], raw[y_col] = a, p, y
    n_valid = int(y.notna().sum())
    print(f"  {crop:22s} sentinel(-1)={n_sent:6d}  zero={n_zero:6d}  "
          f"-> valid yields = {n_valid:6d} ({100 * n_valid / len(raw):4.1f}%)")
    sent_rows.append({"crop": crop, "n_sentinel": n_sent, "n_zero": n_zero,
                      "n_valid": n_valid, "pct_valid": round(100 * n_valid / len(raw), 1)})
pd.DataFrame(sent_rows).to_csv(DIR_TAB / "T01a_sentinel_handling.csv", index=False)

# =============================================== 3. RESHAPE TO LONG FORMAT ====
banner("STEP 3 | RESHAPE TO LONG FORMAT")

ids = ["Dist Code", "Year", "State Code", "State Name", "Dist Name", "district_id"]
frames = []
for crop in CROPS:
    y_col = f"{crop} YIELD (Kg per ha)"
    if y_col not in raw.columns:
        continue
    f = raw[ids].copy()
    f["crop"] = crop
    f["area_1000ha"] = raw[f"{crop} AREA (1000 ha)"]
    f["production_1000t"] = raw[f"{crop} PRODUCTION (1000 tons)"]
    f["yield_kg_ha"] = raw[y_col]
    frames.append(f)

df = pd.concat(frames, ignore_index=True).rename(
    columns={"Dist Code": "dist_code", "Year": "year",
             "State Code": "state_code", "State Name": "state",
             "Dist Name": "district"})

# RABI YEAR CONVENTION (used by every downstream script)
# ICRISAT 'Year' = Y is the agricultural year Y/Y+1. Chickpea, wheat and the
# other focus crops are rabi crops: sown Oct-Nov of Y, harvested Mar-Apr of Y+1.
# Climate and soil-moisture features must therefore span Oct(Y) to Apr(Y+1).
df["rabi_season"] = df["year"].astype(str) + "-" + (df["year"] + 1).astype(str).str[-2:]
df["harvest_year"] = df["year"] + 1

print(f"long rows : {len(df)}   crops: {df['crop'].nunique()}")
print(f"convention: year Y -> sown Oct(Y), harvested Apr(Y+1)   e.g. 2010 -> 2010-11")

# ============================================= 4. CONSISTENCY & PLAUSIBILITY ==
banner("STEP 4 | CONSISTENCY AND PLAUSIBILITY SCREENING")

df["yield_recalc"] = (df["production_1000t"] * 1000.0) / df["area_1000ha"]
df["consistency_pct"] = ((df["yield_kg_ha"] - df["yield_recalc"]).abs()
                         / df["yield_recalc"] * 100)

print("4a. yield vs production/area")
for crop in CROPS:
    s = df.loc[df.crop == crop, "consistency_pct"].dropna()
    if len(s) == 0:
        continue
    print(f"    {crop:22s} median={s.median():6.2f}%   share>5% = {100 * (s > 5).mean():5.2f}%")

print("\n4b. implausible district-mean yields")
plaus_rows = []
for crop in CROPS:
    cap = YIELD_CEILING.get(crop, 8000)
    m = df.crop == crop
    y = df.loc[m, "yield_kg_ha"]
    hi, lo = (y > cap), (y < YIELD_FLOOR) & y.notna()
    n_hi, n_lo, n = int(hi.sum()), int(lo.sum()), int(y.notna().sum())
    df.loc[m & ((df.yield_kg_ha > cap) | ((df.yield_kg_ha < YIELD_FLOOR))), "yield_kg_ha"] = np.nan
    print(f"    {crop:22s} ceiling={cap:5d}  removed above={n_hi:4d}  below floor={n_lo:4d}  "
          f"({100 * (n_hi + n_lo) / max(n, 1):.2f}% of valid)")
    plaus_rows.append({"crop": crop, "ceiling": cap, "n_above": n_hi,
                       "n_below": n_lo, "n_valid_before": n})
pd.DataFrame(plaus_rows).to_csv(DIR_TAB / "T01b_plausibility.csv", index=False)

# ------------------------------------------------------------- 5. FILTERS ----
banner("STEP 5 | FILTERING")

n0 = len(df)
df = df[df["year"] >= START_YEAR]
df = df[df["yield_kg_ha"].notna() & df["area_1000ha"].notna()]
print(f"5a. valid records, year >= {START_YEAR:<10} {n0} -> {len(df)}")

df["meets_area"] = df["area_1000ha"] >= MIN_AREA_1000HA
n_years_total = df["year"].nunique()
cov = (df.groupby(["crop", "district_id"])["meets_area"].sum() / n_years_total).rename("coverage")
keep = cov[cov >= MIN_YEAR_COVERAGE].reset_index()[["crop", "district_id"]]
n1 = len(df)
df = df.merge(keep, on=["crop", "district_id"], how="inner")
df = df[df["meets_area"]].drop(columns=["meets_area"])
print(f"5b. area >= {MIN_AREA_1000HA} kha in >= {MIN_YEAR_COVERAGE:.0%} of seasons   {n1} -> {len(df)}")

cnt = df.groupby(["crop", "district_id"])["year"].nunique().rename("n_years").reset_index()
keep2 = cnt[cnt.n_years >= MIN_YEARS_FOR_TREND][["crop", "district_id"]]
n2 = len(df)
df = df.merge(keep2, on=["crop", "district_id"], how="inner")
print(f"5c. >= {MIN_YEARS_FOR_TREND} seasons per district              {n2} -> {len(df)}")

print("\nretained districts per crop:")
scope = df.groupby("crop").agg(districts=("district_id", "nunique"),
                               states=("state", "nunique"),
                               rows=("year", "size"),
                               yr_min=("year", "min"), yr_max=("year", "max"))
print(scope.to_string())
scope.to_csv(DIR_TAB / "T01c_scope_by_crop.csv")

print(f"\n{PRIMARY} districts by state (top 15):")
st = (df[df.crop == PRIMARY].groupby("state")["district_id"].nunique()
      .sort_values(ascending=False))
print(st.head(15).to_string())
st.to_csv(DIR_TAB / "T01d_primary_crop_by_state.csv")

# ----------------------------------------------------------- 6. DETRENDING ---
banner("STEP 6 | DETRENDING (5 SPECIFICATIONS, per district x crop)")


def t_lin(x, y):
    return np.polyval(np.polyfit(x, y, 1), x)


def t_quad(x, y):
    return np.polyval(np.polyfit(x, y, 2), x)


def t_spl(x, y):
    try:
        return UnivariateSpline(x, y, k=3, s=SPLINE_SMOOTH_FACTOR * len(y) * np.var(y))(x)
    except Exception:
        return t_quad(x, y)


def t_ma(x, y, window=MA_WINDOW):
    s = pd.Series(y, index=x)
    m = np.array(s.rolling(window, center=True, min_periods=1).mean(), dtype=float)
    lin = t_lin(x, y)
    h = window // 2
    m[:h] = lin[:h]
    m[-h:] = lin[-h:]
    return m


def t_loess(x, y, frac=0.40):
    try:
        from statsmodels.nonparametric.smoothers_lowess import lowess
        return lowess(y, x, frac=frac, return_sorted=False)
    except Exception:
        return t_spl(x, y)


METHODS = {"lin": t_lin, "quad": t_quad, "spl": t_spl, "ma": t_ma, "loess": t_loess}

out, slopes = [], []
for (crop, did), g in df.groupby(["crop", "district_id"], sort=False):
    g = g.sort_values("year").copy()
    x = g["year"].to_numpy(float)
    y = g["yield_kg_ha"].to_numpy(float)
    if len(g) < MIN_YEARS_FOR_TREND:
        continue
    slopes.append({"crop": crop, "district_id": did, "state": g.state.iloc[0],
                   "slope_kg_ha_yr": float(np.polyfit(x, y, 1)[0]),
                   "mean_yield": float(y.mean()), "n_years": len(g)})
    for tag, fn in METHODS.items():
        tr = np.asarray(fn(x, y), dtype=float)
        tr = np.where(tr <= 0, np.nan, tr)
        g[f"trend_{tag}"] = tr
        g[f"anom_abs_{tag}"] = y - tr
        g[f"anom_rel_{tag}"] = (y - tr) / tr * 100
    out.append(g)

panel = pd.concat(out, ignore_index=True)
slopes = pd.DataFrame(slopes)

print("technology trend (linear slope, kg/ha/yr):")
for crop in CROPS:
    s = slopes[slopes.crop == crop]
    if len(s) == 0:
        continue
    print(f"  {crop:22s} mean={s.slope_kg_ha_yr.mean():7.2f}  median={s.slope_kg_ha_yr.median():7.2f}  "
          f"%/yr of mean = {100 * s.slope_kg_ha_yr.mean() / s.mean_yield.mean():5.2f}%  n={len(s)}")
slopes.to_csv(DIR_TAB / "T01e_district_trends.csv", index=False)

# ------------------------------- 7. AGREEMENT BETWEEN SPECIFICATIONS (H-M2) ---
banner("STEP 7 | DO THE DETRENDING SPECIFICATIONS AGREE?   (tests H-M2)")

agree = []
for crop in CROPS:
    sub = panel[panel.crop == crop]
    if len(sub) < 100:
        continue
    cols = [f"anom_rel_{t}" for t in METHODS]
    corr = sub[cols].corr().to_numpy()
    iu = np.triu_indices_from(corr, k=1)
    v = corr[iu]
    sds = {t: sub[f"anom_rel_{t}"].std() for t in METHODS}
    spread = 100 * (max(sds.values()) - min(sds.values())) / min(sds.values())
    print(f"  {crop:22s} n={len(sub):6d}  pairwise r: min={v.min():.3f} mean={v.mean():.3f}   "
          f"anomaly SD range {min(sds.values()):.1f}-{max(sds.values()):.1f}%  (spread {spread:.0f}%)")
    agree.append({"crop": crop, "n": len(sub), "min_r": v.min(), "mean_r": v.mean(),
                  "sd_min": min(sds.values()), "sd_max": max(sds.values()),
                  "sd_spread_pct": spread})
pd.DataFrame(agree).to_csv(DIR_TAB / "T01f_detrend_agreement.csv", index=False)

# ------------------------------------------- 8. VARIANCE DECOMPOSITION --------
banner("STEP 8 | VARIANCE DECOMPOSITION  (only the residual is explainable)")

vd = []
for crop in CROPS:
    sub = panel[panel.crop == crop]
    if len(sub) < 100:
        continue
    y = sub["yield_kg_ha"]
    gm = y.mean()
    dm = sub.groupby("district_id")["yield_kg_ha"].transform("mean")
    ym = sub.groupby("year")["yield_kg_ha"].transform("mean")
    v_tot = y.var()
    resid = y - dm - ym + gm
    row = {"crop": crop, "n": len(sub), "mean_yield": gm,
           "pct_spatial": 100 * (dm - gm).var() / v_tot,
           "pct_year": 100 * (ym - gm).var() / v_tot,
           "pct_residual": 100 * resid.var() / v_tot,
           "cv_residual_pct": 100 * resid.std() / gm}
    vd.append(row)
    print(f"  {crop:22s} mean={gm:7.1f}  spatial={row['pct_spatial']:5.1f}%  "
          f"year={row['pct_year']:5.1f}%  residual={row['pct_residual']:5.1f}%  "
          f"CV_resid={row['cv_residual_pct']:5.1f}%")
vd = pd.DataFrame(vd)
vd.to_csv(DIR_TAB / "T01g_variance_decomposition.csv", index=False)

if PRIMARY in vd.crop.values and CONTROL in vd.crop.values:
    rp = vd.loc[vd.crop == PRIMARY, "pct_residual"].iloc[0]
    rc = vd.loc[vd.crop == CONTROL, "pct_residual"].iloc[0]
    print(f"\n  >> {PRIMARY} residual share / {CONTROL} residual share = {rp / rc:.2f}")
    print("     A ratio above 1 is model-free preliminary support for H2:")
    print("     the stored-moisture crop carries more local year-to-year signal")
    print("     than the irrigated control.")

# -------------------------------------------------- 9. WORST SEASONS ---------
banner("STEP 9 | WORST SEASONS  (the most valuable observations - never drop)")

worst = []
for crop in [PRIMARY, CONTROL]:
    sub = panel[panel.crop == crop]
    if len(sub) == 0:
        continue
    ys = sub.groupby("rabi_season")["anom_rel_lin"].mean().sort_values()
    print(f"\n{crop} - 8 worst seasons (mean relative anomaly %)")
    print(ys.head(8).round(1).to_string())
    print(f"  district-seasons below -20%: {100 * (sub['anom_rel_lin'] < -20).mean():.1f}%")
    w = ys.head(8).reset_index()
    w["crop"] = crop
    worst.append(w)
if worst:
    pd.concat(worst).to_csv(DIR_TAB / "T01h_worst_seasons.csv", index=False)

# ------------------------------------------------------- 10. FIGURES ---------
banner("STEP 10 | FIGURES")

show = [c for c in [PRIMARY, CONTROL] if c in panel.crop.values]

fig, axes = plt.subplots(1, len(show), figsize=(6.5 * len(show), 4.6), squeeze=False)
for ax, crop in zip(axes[0], show):
    sub = panel[panel.crop == crop]
    big = sub.groupby("district_id")["area_1000ha"].mean().idxmax()
    g = sub[sub.district_id == big].sort_values("year")
    ax.plot(g.year, g.yield_kg_ha, "o-", color="0.25", ms=3, lw=1, label="observed")
    for tag in METHODS:
        ax.plot(g.year, g[f"trend_{tag}"], lw=1.6, alpha=.85, label=tag)
    ax.set_title(f"{crop} - {big}", fontsize=9)
    ax.set_xlabel("year")
    ax.set_ylabel("yield (kg/ha)")
    ax.legend(fontsize=7, ncol=2)
fig.suptitle("F01a  Technology-trend fits under five specifications")
fig.tight_layout()
fig.savefig(DIR_FIG / "F01a_trend_fits.png", dpi=170)
plt.close(fig)

fig, axes = plt.subplots(1, len(show), figsize=(6.5 * len(show), 4.2), squeeze=False)
for ax, crop in zip(axes[0], show):
    sub = panel[panel.crop == crop]
    for tag in METHODS:
        ax.hist(sub[f"anom_rel_{tag}"].dropna(), bins=80, histtype="step", lw=1.3, label=tag)
    ax.axvline(-20, color="crimson", ls="--", lw=1)
    ax.set_xlim(-100, 100)
    ax.set_title(f"{crop} - relative anomaly", fontsize=9)
    ax.set_xlabel("anomaly (%)")
    ax.legend(fontsize=7)
fig.suptitle("F01b  The target distribution depends on the detrending choice")
fig.tight_layout()
fig.savefig(DIR_FIG / "F01b_anomaly_distributions.png", dpi=170)
plt.close(fig)

if len(vd):
    fig, ax = plt.subplots(figsize=(1.5 * len(vd) + 4, 4.4))
    idx = np.arange(len(vd))
    w = 0.26
    ax.bar(idx - w, vd.pct_spatial, w, label="between-district")
    ax.bar(idx, vd.pct_year, w, label="common-year")
    ax.bar(idx + w, vd.pct_residual, w, label="residual (dist x yr)")
    ax.set_xticks(idx)
    ax.set_xticklabels([c.replace(" ", "\n") for c in vd.crop], fontsize=7)
    ax.set_ylabel("% of total variance")
    ax.set_title("F01c  Variance decomposition of raw yield, by crop")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR_FIG / "F01c_variance_decomposition.png", dpi=170)
    plt.close(fig)

print(f"figures -> {DIR_FIG}")

# --------------------------------------------------------- 11. EXPORT --------
banner("STEP 11 | EXPORT")

keep_cols = ["district_id", "state", "district", "dist_code", "state_code",
             "year", "rabi_season", "harvest_year", "crop",
             "area_1000ha", "production_1000t", "yield_kg_ha"] + \
            [f"{p}_{t}" for t in METHODS for p in ["trend", "anom_abs", "anom_rel"]]
panel = panel[[c for c in keep_cols if c in panel.columns]]

out_file = DIR_PROC / "panel_v2.csv"
panel.to_csv(out_file, index=False)
print(f"panel     : {out_file}")
print(f"shape     : {panel.shape[0]} rows x {panel.shape[1]} cols")
print(f"crops     : {', '.join(sorted(panel['crop'].unique()))}")
print(f"districts : {panel['district_id'].nunique()}   states: {panel['state'].nunique()}")
print(f"seasons   : {panel['rabi_season'].min()} .. {panel['rabi_season'].max()}")

banner("SCRIPT 01 v2 COMPLETE")
print("Done.")
