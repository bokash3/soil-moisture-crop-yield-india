"""
================================================================================
SCRIPT 22 - SATELLITE VERSUS MODEL SOIL MOISTURE, DONE WITH THE RIGHT TOOL
Project : Conditional value of satellite soil moisture for crop yield prediction

WHY SCRIPT 21 HAS TO BE SET ASIDE
Its baseline R2 values were -0.21, -0.37, -0.51, -0.62 and -0.77. An R2 of
-0.77 means the model was far worse than predicting the mean. When the baseline
itself is broken, no contrast built on top of it means anything, and the
signs flipped between model families and between validation designs - gradient
boosting reported the satellite hurting by -0.099 while ridge reported it
helping by +0.142 on the same data.

That is not a finding. It is an underpowered experiment, and reading a
conclusion out of it would be exactly the kind of thing this project has spent
twenty scripts avoiding.

WHAT WENT WRONG, SPECIFICALLY
  * Five seasons. Leave-one-year-out means training on four, and the nested
    design trains on about 64% of 616 rows with 12 to 18 features.
  * District demeaning over five observations. Removing a mean estimated from
    five points costs a fifth of the information and adds noise to every
    predictor.
  * A mismatch: predictors were demeaned within the five-season window while
    the target was still an anomaly defined against the thirty-year trend, so
    its district mean over these five seasons was not zero.

THE RIGHT TOOL FOR THIS QUESTION
The question is narrow - does SMAP carry information about yield that
ERA5-Land does not - and it does not need a flexible learner. Commonality
analysis answers it directly by splitting the explained variance of a linear
model into three parts:

    unique to ERA5-Land   R2(both) - R2(SMAP alone)
    unique to SMAP        R2(both) - R2(ERA5 alone)
    shared                R2(both) - unique(T1) - unique(T3)

It is a decomposition, not a tournament, so it cannot be won by giving one
product more capacity, and its variance is a fraction of a cross-validated
comparison because nothing is held out.

FIXED HERE
The target is demeaned within district over the same five seasons as the
predictors, so both sides of every correlation refer to the same window.

WHAT THIS CAN AND CANNOT SUPPORT
It can support a statement about shared and unique information content over
2015-2019. It cannot support a claim about predictive skill, and none is made.

Inputs  : data/processed/analysis_dataset_vi.csv
          data/processed/smap_monthly_district.csv
Outputs : outputs/tables/T22_*.csv, outputs/figures/F22_*.png
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
F_MAIN = ROOT / "data" / "processed" / "analysis_dataset_vi.csv"
F_SMAP = ROOT / "data" / "processed" / "smap_monthly_district.csv"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_FIG = ROOT / "outputs" / "figures"
for d in (DIR_TAB, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

TARGET = "anom_rel_spl"
PRIMARY, CONTROL = "CHICKPEA", "WHEAT"
SEED = 42
N_BOOT = 2000

ERA_SOIL = ["w1_presow_sm_rootzone", "w3_repro_sm_rootzone", "sm_depletion"]
SMAP_SOIL = ["smap_presow_rz", "smap_repro_rz", "smap_depletion_rz"]
SMAP_ALT = ["smap_presow_rzw", "smap_repro_rzw", "smap_depletion_rzw"]
CONTROLS = ["season_precip_mm", "w3_repro_tmean_c", "evi_peak"]

rng = np.random.default_rng(SEED)


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


def r2_of(X, y):
    if X.shape[1] == 0:
        return 0.0
    return r2_score(y, LinearRegression().fit(X, y).predict(X))


def commonality(y, Xa, Xb):
    """Split explained variance into unique-A, unique-B and shared."""
    both = np.hstack([Xa, Xb])
    r_both, r_a, r_b = r2_of(both, y), r2_of(Xa, y), r2_of(Xb, y)
    uniq_a = r_both - r_b
    uniq_b = r_both - r_a
    return {"r2_both": r_both, "r2_a": r_a, "r2_b": r_b,
            "unique_a": uniq_a, "unique_b": uniq_b,
            "shared": r_both - uniq_a - uniq_b}


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD AND ALIGN")
for f in (F_MAIN, F_SMAP):
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run scripts 17 and 20 first.")

main = pd.read_csv(F_MAIN)
smap = pd.read_csv(F_SMAP)

sm = smap[["district_id", "year"]].copy()
built = {}
for kind, tag in (("sm_rootzone", "rz"), ("sm_rootzone_wetness", "rzw")):
    pre = [f"{m}_smap_{kind}" for m in ("sep", "oct") if f"{m}_smap_{kind}" in smap]
    rep = [f"{m}_smap_{kind}" for m in ("jan", "feb") if f"{m}_smap_{kind}" in smap]
    mat = [f"{m}_smap_{kind}" for m in ("mar", "apr") if f"{m}_smap_{kind}" in smap]
    if pre and rep and mat:
        built[f"smap_presow_{tag}"] = smap[pre].mean(axis=1)
        built[f"smap_repro_{tag}"] = smap[rep].mean(axis=1)
        built[f"smap_depletion_{tag}"] = smap[pre].mean(axis=1) - smap[mat].mean(axis=1)
sm = pd.concat([sm, pd.DataFrame(built, index=sm.index)], axis=1)

df = main.merge(sm, on=["district_id", "year"], how="inner")
allv = ERA_SOIL + SMAP_SOIL + SMAP_ALT + CONTROLS
allv = [c for c in allv if c in df.columns]
df = df.dropna(subset=allv + [TARGET]).reset_index(drop=True)

print(f"paired rows {len(df)}   seasons {df.year.min()}-{df.year.max()}   "
      f"districts {df.district_id.nunique()}")
for c in (PRIMARY, CONTROL):
    print(f"  {c:9s}: {int((df.crop == c).sum())}")

# ===================================================== 2. COMMON WINDOW =======
banner("STEP 2 | PUT TARGET AND PREDICTORS IN THE SAME WINDOW")
print("Script 21 demeaned predictors over these five seasons while the target")
print("was still an anomaly against the thirty-year trend, so its district mean")
print("here was not zero. Both sides are demeaned over the same window now.\n")

work = {}
for c in allv + [TARGET]:
    g = df.groupby(["district_id", "crop"])[c]
    work[f"d_{c}"] = df[c] - g.transform("mean")
df = pd.concat([df, pd.DataFrame(work, index=df.index)], axis=1)

chk = df.groupby(["district_id", "crop"])[f"d_{TARGET}"].mean().abs().max()
print(f"largest district mean of the demeaned target: {chk:.2e}  (should be ~0)")
print(f"sd of demeaned target: {df[f'd_{TARGET}'].std():.2f}%  "
      f"(was {df[TARGET].std():.2f}% before)")

D = lambda lst: [f"d_{c}" for c in lst if f"d_{c}" in df.columns]

# ================================================ 3. SIMPLE CORRELATIONS ======
banner("STEP 3 | PLAIN AND PARTIAL CORRELATIONS")
print("Partial correlation holds the other product constant, so it answers")
print("directly: does this product say anything the other one does not?\n")


def partial_corr(y, x, z):
    """Correlation of y and x after linearly removing z from both."""
    if z.shape[1] == 0:
        return pearsonr(x.ravel(), y)[0]
    ry = y - LinearRegression().fit(z, y).predict(z)
    rx = x.ravel() - LinearRegression().fit(z, x.ravel()).predict(z)
    return pearsonr(rx, ry)[0]


rows = []
for crop in (PRIMARY, CONTROL):
    s = df[df.crop == crop]
    y = s[f"d_{TARGET}"].to_numpy(float)
    print(f"{crop}  (n={len(s)})")
    for era, sat, lab in zip(ERA_SOIL, SMAP_SOIL,
                             ["pre-sowing", "reproductive", "drawdown"]):
        if f"d_{era}" not in s or f"d_{sat}" not in s:
            continue
        xe = s[[f"d_{era}"]].to_numpy(float)
        xs = s[[f"d_{sat}"]].to_numpy(float)
        r_e = pearsonr(xe.ravel(), y)[0]
        r_s = pearsonr(xs.ravel(), y)[0]
        pe = partial_corr(y, xe, xs)
        ps = partial_corr(y, xs, xe)
        print(f"  {lab:14s} ERA5 r={r_e:+.3f} (partial {pe:+.3f})   "
              f"SMAP r={r_s:+.3f} (partial {ps:+.3f})")
        rows.append({"crop": crop, "window": lab, "r_era5": r_e, "r_smap": r_s,
                     "partial_era5": pe, "partial_smap": ps, "n": len(s)})
    print()
pd.DataFrame(rows).to_csv(DIR_TAB / "T22a_partial_correlations.csv", index=False)

# =============================================== 4. COMMONALITY ANALYSIS ======
banner("STEP 4 | COMMONALITY ANALYSIS")
print("Explained variance of the demeaned yield anomaly, split three ways.")
print("Controls (rainfall, reproductive temperature, EVI peak) are partialled")
print("out of everything first, so this is soil-moisture information only.\n")

out = []
for crop in (PRIMARY, CONTROL):
    s = df[df.crop == crop].reset_index(drop=True)
    y = s[f"d_{TARGET}"].to_numpy(float)
    Zc = s[D(CONTROLS)].to_numpy(float)
    if Zc.shape[1]:
        y = y - LinearRegression().fit(Zc, y).predict(Zc)

    for label, satcols in (("volumetric", SMAP_SOIL), ("wetness", SMAP_ALT)):
        Xa = s[D(ERA_SOIL)].to_numpy(float)
        Xb = s[D(satcols)].to_numpy(float)
        if Xa.shape[1] and Xb.shape[1]:
            if Zc.shape[1]:
                Xa = Xa - LinearRegression().fit(Zc, Xa).predict(Zc)
                Xb = Xb - LinearRegression().fit(Zc, Xb).predict(Zc)
            c = commonality(y, Xa, Xb)

            uniq = s.district_id.unique()
            by = {u: np.where(s.district_id.to_numpy() == u)[0] for u in uniq}
            boots = np.empty((N_BOOT, 3))
            for b in range(N_BOOT):
                take = rng.choice(uniq, size=len(uniq), replace=True)
                idx = np.concatenate([by[u] for u in take])
                cb = commonality(y[idx], Xa[idx], Xb[idx])
                boots[b] = [cb["unique_a"], cb["unique_b"], cb["shared"]]

            lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
            print(f"{crop}  ({label} SMAP)   total R2 = {c['r2_both']:.4f}")
            for i, (nm, val) in enumerate([("unique to ERA5-Land", c["unique_a"]),
                                           ("unique to SMAP", c["unique_b"]),
                                           ("shared", c["shared"])]):
                sig = "yes" if (lo[i] > 0 or hi[i] < 0) else "no"
                share = 100 * val / c["r2_both"] if c["r2_both"] > 0 else np.nan
                print(f"    {nm:22s} {val:+.4f}  [{lo[i]:+.4f}, {hi[i]:+.4f}]  "
                      f"{share:5.1f}% of total   sig: {sig}")
            print()
            out.append({"crop": crop, "smap_form": label,
                        "r2_both": c["r2_both"], "unique_era5": c["unique_a"],
                        "unique_smap": c["unique_b"], "shared": c["shared"],
                        "smap_ci_lo": lo[1], "smap_ci_hi": hi[1],
                        "smap_significant": "yes" if (lo[1] > 0 or hi[1] < 0) else "no"})

C = pd.DataFrame(out)
C.to_csv(DIR_TAB / "T22b_commonality.csv", index=False)

# ============================================================= 5. READING ====
banner("STEP 5 | READING")
for crop in (PRIMARY, CONTROL):
    s = C[C.crop == crop]
    if s.empty:
        continue
    nsig = int((s.smap_significant == "yes").sum())
    print(f"{crop}: SMAP unique contribution significant in {nsig} of {len(s)} forms")
    for _, r in s.iterrows():
        print(f"  {r.smap_form:10s} unique SMAP {r.unique_smap:+.4f}  "
              f"unique ERA5 {r.unique_era5:+.4f}  shared {r.shared:+.4f}")
    print()

print("READ THIS AS INFORMATION CONTENT, NOT SKILL.")
print("A large shared term with small unique terms means the two products say")
print("nearly the same thing about yield - which is itself a finding, since one")
print("is a satellite product and the other is rainfall through a land model.")
print("A significant unique SMAP term means the satellite sees something the")
print("model does not.")
print("\nFive seasons, 130 districts. This supports a statement about shared and")
print("unique information over 2015-2019 and nothing about predictive skill.")

# ============================================================= 6. FIGURE =====
banner("STEP 6 | FIGURE")
if len(C):
    fig, ax = plt.subplots(figsize=(9, 4.4))
    sub = C[C.smap_form == "volumetric"].set_index("crop")
    idx = np.arange(len(sub))
    ax.bar(idx - 0.25, sub.unique_era5, 0.25, label="unique ERA5-Land")
    ax.bar(idx, sub.unique_smap, 0.25, label="unique SMAP")
    ax.bar(idx + 0.25, sub.shared, 0.25, label="shared")
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(idx)
    ax.set_xticklabels(sub.index)
    ax.set_ylabel("share of explained variance")
    ax.set_title("F22  Where the soil-moisture information lives, 2015-2019",
                 fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(DIR_FIG / "F22_commonality.png", dpi=170)
    plt.close(fig)
    print(f"figure -> {DIR_FIG / 'F22_commonality.png'}")

banner("SCRIPT 22 COMPLETE")
print("Done.")
