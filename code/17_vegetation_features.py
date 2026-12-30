"""
================================================================================
SCRIPT 17 - DIAGNOSE THE VEGETATION SIGNAL AND BUILD RABI-SPECIFIC FEATURES
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT SCRIPT 16 RETURNED, AND WHY THE CHECK LOOKED WRONG
The extraction completed cleanly, but mean NDVI was almost flat across the
season: 0.509 in October, 0.511 in January, 0.518 in February.

The check that flagged this was mine and it was agronomically naive. October in
India is not a bare month. Kharif cotton, pigeonpea and rice are still standing
or only part-harvested, so a high October NDVI is exactly what should happen.
Expecting January to tower over October was wrong.

THE REAL ISSUE IS DILUTION, NOT ERROR
The cropland mask marks land that is cropped at some point in the year. It
cannot tell a field sown to rabi chickpea from one left fallow after kharif. A
district mean therefore blends rabi crop, post-harvest residue and bare soil,
and a flat seasonal profile is what that blend looks like.

WHY THIS MAY MATTER LESS THAN IT APPEARS
The models never see absolute NDVI: every predictor is converted to a
within-district anomaly. The district's own blend of land uses is roughly
constant from year to year, so it cancels. What survives is the year-to-year
deviation - and a poor rabi year should still darken the district in January
relative to its own normal.

Whether that survives dilution is an empirical question, so this script
measures it rather than assuming it either way, BEFORE any model is fitted.

WHAT IS BUILT
Features designed to isolate the rabi crop from the annual background:
  ndvi_peak       highest value in Jan-Mar, the rabi canopy maximum
  ndvi_amplitude  peak minus the Oct-Nov trough - the rabi crop's own growth,
                  with the permanent background subtracted out
  ndvi_integral   summed Nov-Apr, a proxy for season-long canopy duration
  ndvi_greenup    January minus November, the establishment rate

Amplitude is the important one: by differencing within the season it removes
whatever is green all year, which is precisely the contamination above.

Inputs  : data/processed/modis_monthly_district.csv
          data/processed/analysis_dataset.csv
Outputs : data/processed/analysis_dataset_vi.csv
          outputs/tables/T17_*.csv, outputs/figures/F17_*.png
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
F_VI = ROOT / "data" / "processed" / "modis_monthly_district.csv"
F_AN = ROOT / "data" / "processed" / "analysis_dataset.csv"
DIR_PROC = ROOT / "data" / "processed"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_FIG = ROOT / "outputs" / "figures"
for d in (DIR_PROC, DIR_TAB, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

TARGET = "anom_rel_spl"
PRIMARY, CONTROL = "CHICKPEA", "WHEAT"
MONTHS = ["oct", "nov", "dec", "jan", "feb", "mar", "apr"]


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")
for f in (F_VI, F_AN):
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run scripts 11 and 16 first.")

vi = pd.read_csv(F_VI)
an = pd.read_csv(F_AN)
print(f"vegetation rows : {len(vi)}   districts {vi.district_id.nunique()}   "
      f"seasons {vi.rabi_season.nunique()}")
print(f"analysis rows   : {len(an)}   districts {an.district_id.nunique()}   "
      f"seasons {an.rabi_season.nunique()}")

# ================================================= 2. SEASONAL PROFILE ========
banner("STEP 2 | WHAT DOES THE SEASON ACTUALLY LOOK LIKE?")

paired = set(an.district_id.unique())
sub = vi[vi.district_id.isin(paired)]
print(f"vegetation rows inside the paired sample: {len(sub)}\n")

prof = pd.DataFrame({
    "ndvi": [sub[f"{m}_ndvi"].mean() for m in MONTHS],
    "evi": [sub[f"{m}_evi"].mean() for m in MONTHS],
    "ndvi_sd": [sub[f"{m}_ndvi"].std() for m in MONTHS],
}, index=MONTHS)
print(prof.round(3).to_string())

peak_m = prof.ndvi.idxmax()
trough_m = prof.ndvi.idxmin()
print(f"\npeak month   : {peak_m}  ({prof.ndvi.max():.3f})")
print(f"trough month : {trough_m}  ({prof.ndvi.min():.3f})")
print(f"amplitude    : {prof.ndvi.max() - prof.ndvi.min():.3f}")
if prof.ndvi.max() - prof.ndvi.min() < 0.05:
    print("\nThe seasonal swing is small, which is the dilution described in the")
    print("header: the district mean mixes rabi crop with fallow and with")
    print("whatever stays green year round.")
prof.to_csv(DIR_TAB / "T17a_seasonal_profile.csv")

# ================================================= 3. BUILD VI FEATURES =======
banner("STEP 3 | BUILD RABI-SPECIFIC FEATURES")

feat = vi[["district_id", "year", "rabi_season"]].copy()
new = {}
for tag in ("ndvi", "evi"):
    cols = {m: f"{m}_{tag}" for m in MONTHS if f"{m}_{tag}" in vi.columns}
    if len(cols) < 5:
        continue
    peak = vi[[cols[m] for m in ("jan", "feb", "mar") if m in cols]].max(axis=1)
    trough = vi[[cols[m] for m in ("oct", "nov") if m in cols]].min(axis=1)
    new[f"{tag}_peak"] = peak
    new[f"{tag}_trough"] = trough
    new[f"{tag}_amplitude"] = peak - trough
    new[f"{tag}_integral"] = vi[[cols[m] for m in
                                 ("nov", "dec", "jan", "feb", "mar", "apr")
                                 if m in cols]].sum(axis=1)
    new[f"{tag}_greenup"] = vi[cols["jan"]] - vi[cols["nov"]]
    new[f"{tag}_senescence"] = vi[cols["feb"]] - vi[cols["apr"]]
    for m in MONTHS:
        if m in cols:
            new[f"{tag}_{m}"] = vi[cols[m]]

feat = pd.concat([feat, pd.DataFrame(new, index=feat.index)], axis=1)
vi_cols = [c for c in feat.columns if c not in ("district_id", "year", "rabi_season")]
print(f"vegetation features built: {len(vi_cols)}")
print("  derived : " + ", ".join(c for c in vi_cols if not c[-4:-3] == "_"
                                 and c.split("_")[-1] not in MONTHS))

# ============================================================== 4. MERGE ======
banner("STEP 4 | MERGE INTO THE ANALYSIS DATASET")

before = len(an)
df = an.merge(feat.drop(columns=["rabi_season"]), on=["district_id", "year"],
              how="left", validate="many_to_one")
have = df["ndvi_peak"].notna()
print(f"analysis rows            : {before}")
print(f"rows with vegetation data: {int(have.sum())}  ({100 * have.mean():.1f}%)")
print(f"seasons covered          : {int(df.loc[have, 'year'].min())} to "
      f"{int(df.loc[have, 'year'].max())}")
print("\nThe uncovered rows are seasons before 2000, which MODIS predates.")
print("Two samples are carried forward and both are reported:")
print(f"  full     1990-2019, no vegetation indices : {before} rows")
print(f"  enhanced 2000-2019, with vegetation indices: {int(have.sum())} rows")

# ============================================= 5. DOES THE SIGNAL SURVIVE? ====
banner("STEP 5 | DOES THE VEGETATION SIGNAL SURVIVE DILUTION?")
print("Correlating WITHIN-DISTRICT anomalies, which is how the models see it.")
print("This is the decisive test: absolute level does not matter, year-to-year")
print("deviation does.\n")

sub = df[have].copy()
key = ["ndvi_peak", "ndvi_amplitude", "ndvi_integral", "ndvi_greenup",
       "ndvi_jan", "ndvi_feb", "ndvi_mar", "evi_peak", "evi_amplitude"]
key = [c for c in key if c in sub.columns]

for c in key + ["w1_presow_sm_rootzone", "season_precip_mm"]:
    if c in sub.columns:
        g = sub.groupby(["district_id", "crop"])[c]
        sub[f"z_{c}"] = (sub[c] - g.transform("mean")) / g.transform("std").replace(0, np.nan)

rows = []
for crop in (PRIMARY, CONTROL):
    s = sub[sub.crop == crop]
    print(f"{crop}  (n={len(s)})")
    for c in key:
        zc = f"z_{c}"
        if zc not in s.columns:
            continue
        d = s[[zc, TARGET]].dropna()
        if len(d) < 100:
            continue
        r, p = pearsonr(d[zc], d[TARGET])
        rho, _ = spearmanr(d[zc], d[TARGET])
        flag = "***" if abs(r) > 0.25 else ("**" if abs(r) > 0.15 else "")
        print(f"  {c:18s} r = {r:+.3f}  rho = {rho:+.3f}  p = {p:.1e}  {flag}")
        rows.append({"crop": crop, "feature": c, "pearson_r": r,
                     "spearman_rho": rho, "p_value": p, "n": len(d)})
    # reference points from the predictors already in hand
    for c in ["w1_presow_sm_rootzone", "season_precip_mm"]:
        zc = f"z_{c}"
        if zc in s.columns:
            d = s[[zc, TARGET]].dropna()
            r, _ = pearsonr(d[zc], d[TARGET])
            print(f"  {'(' + c + ')':18s} r = {r:+.3f}   <- for comparison")
    print()

pd.DataFrame(rows).to_csv(DIR_TAB / "T17b_vi_correlations.csv", index=False)

banner("STEP 6 | READING")
best = pd.DataFrame(rows)
if len(best):
    for crop in (PRIMARY, CONTROL):
        s = best[best.crop == crop]
        if s.empty:
            continue
        top = s.loc[s.pearson_r.abs().idxmax()]
        print(f"{crop}: strongest vegetation predictor is {top.feature} "
              f"at r = {top.pearson_r:+.3f}")
        if abs(top.pearson_r) > 0.25:
            print("  -> Strong. Dilution did not destroy the signal. Adding these")
            print("     should lift skill materially, and it raises the bar that")
            print("     soil moisture must clear, which is the stronger test.")
        elif abs(top.pearson_r) > 0.15:
            print("  -> Moderate. Worth including, but a rabi-specific mask")
            print("     (pixels green in Jan-Feb and bare in Aug-Sep) would")
            print("     likely sharpen it further.")
        else:
            print("  -> Weak. Dilution has cost most of the signal. The next move")
            print("     is a rabi-specific mask rather than more features.")
        print()

# ============================================================= 7. FIGURE ======
banner("STEP 7 | FIGURE")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
axes[0].plot(range(len(MONTHS)), prof.ndvi, "o-", label="NDVI")
axes[0].plot(range(len(MONTHS)), prof.evi, "s--", label="EVI")
axes[0].set_xticks(range(len(MONTHS)))
axes[0].set_xticklabels(MONTHS)
axes[0].set_ylabel("index value")
axes[0].set_title("Mean seasonal profile, cropland pixels", fontsize=10)
axes[0].legend(fontsize=8)

if len(best):
    piv = best.pivot(index="feature", columns="crop", values="pearson_r")
    piv.plot(kind="barh", ax=axes[1])
    axes[1].axvline(0, color="k", lw=.8)
    axes[1].set_xlabel("correlation with yield anomaly")
    axes[1].set_title("Vegetation anomaly vs yield anomaly", fontsize=10)
    axes[1].tick_params(labelsize=7)
fig.suptitle("F17  Does the vegetation signal survive district-scale dilution?",
             fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F17_vi_signal.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F17_vi_signal.png'}")

out = DIR_PROC / "analysis_dataset_vi.csv"
df.to_csv(out, index=False)
print(f"\nwritten : {out}   ({df.shape[0]} x {df.shape[1]})")

banner("SCRIPT 17 COMPLETE")
print("Done.")
