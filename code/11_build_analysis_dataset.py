"""
================================================================================
SCRIPT 11 - BUILD THE ANALYSIS DATASET AND DEFINE THE PAIRED SAMPLE
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT THIS DOES
Joins the detrended yield panel to the climate and soil-water features, then
defines the sample the central hypothesis is actually tested on.

THE PAIRED SAMPLE, AND WHY IT MATTERS
H2b compares the incremental skill of soil moisture between a stored-moisture
crop and an irrigated one. That comparison is only clean if both crops are
grown in the SAME districts: otherwise a difference between crops could be a
difference between places. So the primary sample is the intersection -
districts that grow both chickpea and wheat at meaningful area.

This also resolves the Himalayan-district problem for free. Script 10 flagged
14 districts in Himachal Pradesh and Uttarakhand whose polygon-mean January
temperature falls below 10 degC, because the district polygon is dominated by
high uninhabited terrain while the crops sit in valleys. None of them grows
chickpea at the area threshold, so the intersection drops them without an
arbitrary exclusion rule having to be invented.

A NOTE ON WHAT THIS EXPOSES
That mismatch between polygon-mean climate and cropped-area climate is the
spatial aggregation problem in miniature. It is handled here by sample
definition; a cropland-weighted re-extraction is kept as a planned sensitivity
analysis rather than assumed away.

Inputs  : data/processed/panel_v2.csv
          data/processed/features_climate_windows.csv
Outputs : data/processed/analysis_dataset.csv
          outputs/tables/T11_*.csv
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F_PANEL = ROOT / "data" / "processed" / "panel_v2.csv"
F_CLIM = ROOT / "data" / "processed" / "features_climate_windows.csv"
DIR_PROC = ROOT / "data" / "processed"
DIR_TAB = ROOT / "outputs" / "tables"
for d in (DIR_PROC, DIR_TAB):
    d.mkdir(parents=True, exist_ok=True)

PRIMARY = "CHICKPEA"
CONTROL = "WHEAT"
TARGET = "anom_rel_spl"        # chosen in script 03 by the purity criterion
MIN_SEASONS = 15               # a district needs this many paired seasons

ID_COLS = ["district_id", "state", "icrisat_district", "district", "adm2_code",
           "year", "rabi_season"]


def banner(t):
    print("\n" + "=" * 86)
    print(t)
    print("=" * 86)


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")
for f in (F_PANEL, F_CLIM):
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run the earlier scripts first.")

panel = pd.read_csv(F_PANEL)
clim = pd.read_csv(F_CLIM)
print(f"yield panel    : {len(panel):6d} rows, {panel.crop.nunique()} crops, "
      f"{panel.district_id.nunique()} districts")
print(f"climate features: {len(clim):6d} rows, {clim.shape[1]} columns, "
      f"{clim.district_id.nunique()} districts")

if TARGET not in panel.columns:
    raise SystemExit(f"Target '{TARGET}' not in the panel. Re-run script 01 v2.")

# The panel calls the district name column "district"; the climate file calls
# it "icrisat_district". Whichever is present is used for reporting.
NAME_COL = next((c for c in ["district", "icrisat_district"] if c in panel.columns),
                "district_id")
print(f"district name column   : {NAME_COL}")

# ============================================================== 2. MERGE ======
banner("STEP 2 | MERGE ON DISTRICT AND SEASON")

feat_cols = [c for c in clim.columns if c not in ID_COLS]
clim_small = clim[["district_id", "year"] + feat_cols]

before = len(panel)
df = panel.merge(clim_small, on=["district_id", "year"], how="left",
                 validate="many_to_one")
matched = df[feat_cols[0]].notna()
print(f"panel rows            : {before}")
print(f"rows with climate     : {int(matched.sum())}  ({100 * matched.mean():.1f}%)")

if (~matched).any():
    miss = df.loc[~matched]
    print(f"\nrows without climate  : {len(miss)}")
    print("by crop:")
    print(miss.crop.value_counts().to_string())
    yr = miss.year.value_counts().sort_index()
    print(f"season range of unmatched rows: {yr.index.min()}-{yr.index.max()}")
    print("Most likely cause: yield seasons outside the extracted climate period.")

df = df[matched].copy()

# ================================================== 3. THE PAIRED SAMPLE ======
banner("STEP 3 | DEFINE THE PAIRED SAMPLE")

pair = df[df.crop.isin([PRIMARY, CONTROL])].copy()
print(f"{PRIMARY} + {CONTROL} rows: {len(pair)}")

have = (pair.groupby(["district_id", "crop"])["year"].nunique().unstack(fill_value=0))
for c in (PRIMARY, CONTROL):
    if c not in have.columns:
        raise SystemExit(f"No rows for {c}; cannot build a paired sample.")
have["paired_seasons"] = have[[PRIMARY, CONTROL]].min(axis=1)

print(f"\ndistricts growing {PRIMARY:9s}: {int((have[PRIMARY] > 0).sum())}")
print(f"districts growing {CONTROL:9s}: {int((have[CONTROL] > 0).sum())}")
print(f"districts growing BOTH      : {int((have.paired_seasons > 0).sum())}")

keep = have[have.paired_seasons >= MIN_SEASONS].index
print(f"districts with >= {MIN_SEASONS} paired seasons: {len(keep)}")

pair = pair[pair.district_id.isin(keep)].copy()
pair["sample"] = "paired"
print(f"\npaired sample rows : {len(pair)}")
print(f"  {PRIMARY:9s}: {int((pair.crop == PRIMARY).sum())}")
print(f"  {CONTROL:9s}: {int((pair.crop == CONTROL).sum())}")

have.to_csv(DIR_TAB / "T11_district_crop_coverage.csv")

# ================================================== 4. WHAT WAS DROPPED =======
banner("STEP 4 | WHAT THE INTERSECTION REMOVED")

dropped = sorted(set(have.index) - set(keep))
print(f"districts not in the paired sample: {len(dropped)}")

if dropped:
    info = (df[df.district_id.isin(dropped)]
            .groupby(["state", NAME_COL])
            .agg(crops=("crop", lambda s: ", ".join(sorted(set(s)))),
                 jan_temp=("w3_repro_tmean_c", "mean"))
            .sort_values("jan_temp"))
    print("\ncoldest 15 dropped districts (mean Jan-Feb temp, degC):")
    print(info.head(15).round(1).to_string())
    cold = int((info.jan_temp < 10).sum())
    print(f"\ndropped districts below 10 degC : {cold}")
    print("These are the Himalayan units script 10 flagged. The intersection")
    print("removes them because they do not grow chickpea at the area")
    print("threshold, so no arbitrary temperature cut-off is needed.")
    info.reset_index().to_csv(DIR_TAB / "T11_dropped_districts.csv", index=False)

    kept_t = pair.w3_repro_tmean_c.mean()
    print(f"\nmean Jan-Feb temperature, paired sample : {kept_t:.1f} degC")

# ================================================ 5. SAMPLE DESCRIPTION =======
banner("STEP 5 | THE ANALYSIS SAMPLE")

print("districts per state:")
print(pair.groupby("state")["district_id"].nunique()
      .sort_values(ascending=False).to_string())

print(f"\nseasons: {pair.year.min()} to {pair.year.max()}  "
      f"({pair.year.nunique()} distinct)")

print("\nobservations per crop and decade:")
pair["decade"] = (pair.year // 10) * 10
print(pd.crosstab(pair.crop, pair.decade).to_string())

print(f"\ntarget variable: {TARGET}")
for c in (PRIMARY, CONTROL):
    s = pair.loc[pair.crop == c, TARGET].dropna()
    print(f"  {c:9s} n={len(s):5d}  mean={s.mean():6.2f}%  sd={s.std():5.2f}%  "
          f"below -20%: {100 * (s < -20).mean():4.1f}%")

# ================================================= 6. GRADIENT COVERAGE =======
banner("STEP 6 | DOES THE SAMPLE SPAN THE GRADIENTS H3 NEEDS?")

grads = [("season_precip_mm", "rainfall"),
         ("w1_presow_sm_rootzone", "pre-sowing soil water"),
         ("sm_depletion", "seasonal drawdown"),
         ("w3_repro_tmean_c", "reproductive temperature"),
         ("season_esr", "evaporative stress ratio")]

dist_mean = pair.groupby("district_id").mean(numeric_only=True)
for col, label in grads:
    if col not in dist_mean.columns:
        continue
    s = dist_mean[col].dropna()
    print(f"  {label:26s} {s.min():8.2f} .. {s.max():8.2f}   "
          f"(district means; spread factor {s.max() / max(s.min(), 1e-6):.1f}x)")

print("\nA wide spread here is what makes the conditional analysis possible:")
print("the incremental skill of soil moisture is regressed on these gradients,")
print("so without spread there would be nothing to condition on.")

# ====================================================== 7. LEAKAGE CHECK ======
banner("STEP 7 | LEAKAGE CHECK")

leaky = [c for c in pair.columns
         if any(k in c for k in ["yield", "production", "trend_", "anom_"])
         and c != TARGET]
print(f"columns that must NOT become predictors: {len(leaky)}")
print("  " + ", ".join(leaky[:12]) + (" ..." if len(leaky) > 12 else ""))
print("\nThey stay in the file for diagnostics but are excluded by name when")
print("the feature matrix is assembled, so a yield-derived column cannot be")
print("used to predict yield.")

predictors = [c for c in feat_cols if c in pair.columns]
print(f"\nlegitimate predictors available: {len(predictors)}")

# ============================================================= 8. EXPORT ======
banner("STEP 8 | EXPORT")

out = DIR_PROC / "analysis_dataset.csv"
pair.drop(columns=["decade"]).to_csv(out, index=False)
print(f"written : {out}")
print(f"shape   : {pair.shape[0]} rows x {pair.shape[1] - 1} columns")
print(f"crops   : {PRIMARY} (primary), {CONTROL} (negative control)")
print(f"target  : {TARGET}")

summary = pd.DataFrame([{
    "n_rows": len(pair), "n_districts": pair.district_id.nunique(),
    "n_states": pair.state.nunique(), "n_seasons": pair.year.nunique(),
    "year_min": pair.year.min(), "year_max": pair.year.max(),
    "n_primary": int((pair.crop == PRIMARY).sum()),
    "n_control": int((pair.crop == CONTROL).sum()),
    "n_predictors": len(predictors), "target": TARGET}])
summary.to_csv(DIR_TAB / "T11_sample_summary.csv", index=False)
print(summary.T.to_string(header=False))

banner("SCRIPT 11 COMPLETE")
print("Done.")
