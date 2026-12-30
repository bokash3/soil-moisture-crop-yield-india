"""
================================================================================
SCRIPT 26 - CONDITIONAL ANALYSIS, REBUILT ON THE RABI BASELINE
Project : Conditional value of soil water for crop yield anomaly prediction

WHY THIS RERUN
Script 19 ran the conditional analysis against the diluted vegetation baseline.
That baseline has since been replaced: with a rabi-specific mask the
soil-water contribution rose from +0.046 to +0.066 for chickpea under nested
validation, and the per-district gains that feed the meta-regression change
with it. The conditional analysis has to be rebuilt on the current baseline
rather than carried forward.

A NEW COVARIATE
Script 24 produced `rabi_fraction`: the share of a district's cropland that
passes the rabi phenological test, spanning 0.016 to 0.999. It measures rabi
cropping intensity.

It is NOT a measure of irrigation and is not used as one. What it plausibly
carries is information correlated with irrigation access, because sustaining a
large rabi-sown area in a dry district generally requires supplementary water.
That interpretation is checked before the variable is used, not assumed: if it
does not track wheat area share and aridity in the expected directions, it is
reported as a descriptor of cropping intensity and nothing more.

The pre-registered H2a - skill gain against irrigation FRACTION - remains
untested. This is a related but weaker question, and the paper must say so.

WHAT IS TESTED
  1. Does the per-district skill gain still differ by crop once agro-hydrology
     is held constant, on the new baseline?
  2. Does the gain decline as rabi cropping intensity rises, as it should if
     intensity tracks supplementary water?
  3. Do the aridity and drawdown gradients behave any differently now?

Input   : data/processed/analysis_dataset_rabi.csv
Outputs : outputs/tables/T26_*.csv, outputs/figures/F26_*.png
================================================================================
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV, LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from scipy.stats import pearsonr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
F_IN = ROOT / "data" / "processed" / "analysis_dataset_rabi.csv"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_FIG = ROOT / "outputs" / "figures"
for d in (DIR_TAB, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

TARGET = "anom_rel_spl"
PRIMARY, CONTROL = "CHICKPEA", "WHEAT"
SEED = 42
N_BOOT = 2000
N_SBLOCK, N_TBLOCK = 5, 4
MIN_TEST = 20
MIN_OBS_PER_DISTRICT = 12
DESIGNS = ["LOYO", "NESTED"]

CLIM = ["w3_repro_tmean_c", "w4_matur_heat_excess", "w2_veg_precip_mm",
        "season_precip_mm", "w3_repro_vpd_max_kpa", "season_srad_mj_day"]
DEMAND = ["season_pet_mm", "season_water_deficit_mm"]
VEG = ["revi_peak", "rndvi_integral", "rndvi_feb", "rndvi_amplitude"]
SOIL = ["w1_presow_sm_rootzone", "w3_repro_sm_rootzone", "sm_depletion"]

rng = np.random.default_rng(SEED)


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


def gbm():
    return HistGradientBoostingRegressor(
        max_depth=3, max_iter=300, learning_rate=0.05, min_samples_leaf=30,
        l2_regularization=2.0, early_stopping=False, random_state=SEED)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def make_splits(sub, design):
    if design == "LOYO":
        return [((sub.year != y).to_numpy(), (sub.year == y).to_numpy())
                for y in np.sort(sub.year.unique())]
    return [(((sub.sblock != a) & (sub.tblock != b)).to_numpy(),
             ((sub.sblock == a) & (sub.tblock == b)).to_numpy())
            for a in range(N_SBLOCK) for b in range(N_TBLOCK)]


def oof(sub, feats, design, model_fn):
    X, y = sub[feats].to_numpy(float), sub[TARGET].to_numpy(float)
    p = np.full(len(sub), np.nan)
    for tr, te in make_splits(sub, design):
        if te.sum() < MIN_TEST or tr.sum() < 150:
            continue
        m = model_fn()
        m.fit(X[tr], y[tr])
        p[te] = m.predict(X[te])
    return y, p


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")
if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 25 first.")

df = pd.read_csv(F_IN)
need = CLIM + DEMAND + VEG + SOIL + [TARGET, "rabi_fraction"]
missing = [c for c in need if c not in df.columns]
if missing:
    raise SystemExit(f"Columns absent: {missing}")
df = df.dropna(subset=need).reset_index(drop=True)
print(f"rows {len(df)}   districts {df.district_id.nunique()}   "
      f"seasons {df.year.min()}-{df.year.max()}")

zcols = [c for c in df.columns if c.startswith("z_")]
if not zcols:
    work = {}
    for c in CLIM + DEMAND + VEG + SOIL:
        g = df.groupby(["district_id", "crop"])[c]
        sd = g.transform("std").replace(0, np.nan)
        work[f"z_{c}"] = (df[c] - g.transform("mean")) / sd
    df = pd.concat([df, pd.DataFrame(work, index=df.index)], axis=1)
    df[list(work)] = df[list(work)].fillna(0.0)

if "sblock" not in df.columns:
    states = sorted(df.state.unique())
    perm = rng.permutation(len(states))
    years = np.sort(df.year.unique())
    edges = np.array_split(years, N_TBLOCK)
    df = pd.concat([df, pd.DataFrame({
        "sblock": df.state.map({s: int(perm[i] % N_SBLOCK)
                                for i, s in enumerate(states)}),
        "tblock": df.year.map({int(y): i for i, g in enumerate(edges) for y in g}),
    }, index=df.index)], axis=1)

Z = lambda lst: [f"z_{c}" for c in lst]
BASE = Z(CLIM + DEMAND + VEG)
WITH_SOIL = Z(CLIM + DEMAND + VEG + SOIL)
print(f"baseline {len(BASE)} features (rabi-mask vegetation)   "
      f"with soil {len(WITH_SOIL)}")

# ============================================ 2. VALIDATE THE NEW COVARIATE ===
banner("STEP 2 | WHAT DOES rabi_fraction TRACK?")
print("Checked before use. If these fail, it is cropping intensity only.\n")

dd = (df.groupby("district_id")
      .agg(rabi_fraction=("rabi_fraction", "mean"),
           precip=("season_precip_mm", "mean"),
           pet=("season_pet_mm", "mean"),
           presow_sm=("w1_presow_sm_rootzone", "mean"),
           depletion=("sm_depletion", "mean"),
           repro_temp=("w3_repro_tmean_c", "mean")))
dd["aridity"] = dd.precip / dd.pet.replace(0, np.nan)

area = df.pivot_table(index="district_id", columns="crop",
                      values="area_1000ha", aggfunc="mean")
checks = []
if {PRIMARY, CONTROL}.issubset(area.columns):
    share = (area[CONTROL] / (area[CONTROL] + area[PRIMARY])).rename("wheat_share")
    d = pd.concat([dd.rabi_fraction, share], axis=1).dropna()
    r, p = pearsonr(d.rabi_fraction, d.wheat_share)
    print(f"  wheat area share   r = {r:+.3f}  p = {p:.1e}   "
          f"(positive supports an irrigation reading)")
    checks.append(("wheat_area_share", r, p))

for col, lab in [("aridity", "aridity (P/PET)"),
                 ("presow_sm", "pre-sowing soil water"),
                 ("repro_temp", "reproductive temperature")]:
    d = dd[["rabi_fraction", col]].dropna()
    r, p = pearsonr(d.rabi_fraction, d[col])
    print(f"  {lab:26s} r = {r:+.3f}  p = {p:.1e}")
    checks.append((lab, r, p))
pd.DataFrame(checks, columns=["check", "r", "p"]).to_csv(
    DIR_TAB / "T26a_rabi_fraction_checks.csv", index=False)

print(f"\nrabi_fraction: {dd.rabi_fraction.min():.3f} .. "
      f"{dd.rabi_fraction.max():.3f}   mean {dd.rabi_fraction.mean():.3f}")

# ================================================= 3. PER-DISTRICT GAIN =======
banner("STEP 3 | SKILL GAIN, DISTRICT BY DISTRICT, ON THE NEW BASELINE")

gains = []
t0 = time.time()
for design in DESIGNS:
    for mname, mfn in {"gbm": gbm, "ridge": ridge}.items():
        for crop in (PRIMARY, CONTROL):
            sub = df[df.crop == crop].reset_index(drop=True)
            y, p_base = oof(sub, BASE, design, mfn)
            _, p_soil = oof(sub, WITH_SOIL, design, mfn)
            ok = ~np.isnan(p_base) & ~np.isnan(p_soil)
            tmp = sub.loc[ok, ["district_id", "state"]].copy()
            tmp["y"] = y[ok]
            tmp["e_base"] = (y[ok] - p_base[ok]) ** 2
            tmp["e_soil"] = (y[ok] - p_soil[ok]) ** 2
            for did, g in tmp.groupby("district_id"):
                if len(g) < MIN_OBS_PER_DISTRICT:
                    continue
                sst = ((g.y - g.y.mean()) ** 2).sum()
                if sst > 0:
                    gains.append({"design": design, "model": mname, "crop": crop,
                                  "district_id": did, "state": g.state.iloc[0],
                                  "n": len(g),
                                  "gain": (g.e_base.sum() - g.e_soil.sum()) / sst})
        print(f"  {design:7s} {mname:5s} done  [{time.time() - t0:5.0f}s]")

G = pd.DataFrame(gains)
G.to_csv(DIR_TAB / "T26b_district_gains.csv", index=False)
print("\nmean gain by crop:")
print(G.groupby(["design", "model", "crop"]).gain
      .agg(["count", "mean", "median", "std"]).round(4).to_string())

# ============================================== 4. META-REGRESSION ============
banner("STEP 4 | META-REGRESSION")
print("Predictors standardised; bootstrap resamples districts.\n")

M = G.merge(dd.reset_index(), on="district_id", how="left")
M["is_primary"] = (M.crop == PRIMARY).astype(int)
COVS = ["aridity", "presow_sm", "depletion", "repro_temp", "rabi_fraction"]

rows = []
for design in DESIGNS:
    for mname in ("gbm", "ridge"):
        s = M[(M.design == design) & (M.model == mname)].dropna(
            subset=COVS + ["gain"]).reset_index(drop=True)
        if len(s) < 50:
            continue
        X = s[COVS + ["is_primary"]].to_numpy(float)
        k = len(COVS)
        X[:, :k] = (X[:, :k] - X[:, :k].mean(0)) / X[:, :k].std(0)
        yv = s.gain.to_numpy(float)
        fit = LinearRegression().fit(X, yv)
        names = COVS + [f"is_{PRIMARY.lower()}"]

        uniq = s.district_id.unique()
        by = {u: np.where(s.district_id.to_numpy() == u)[0] for u in uniq}
        boots = np.empty((N_BOOT, X.shape[1]))
        for b in range(N_BOOT):
            take = rng.choice(uniq, size=len(uniq), replace=True)
            i = np.concatenate([by[u] for u in take])
            boots[b] = LinearRegression().fit(X[i], yv[i]).coef_

        print(f"--- {design}, {mname}  (n={len(s)}) ---")
        for j, nm in enumerate(names):
            lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
            sig = "yes" if (lo > 0 or hi < 0) else "no"
            mark = "  <--" if nm in ("rabi_fraction", f"is_{PRIMARY.lower()}") else ""
            print(f"  {nm:16s} beta = {fit.coef_[j]:+.4f}  "
                  f"[{lo:+.4f}, {hi:+.4f}]  sig: {sig}{mark}")
            rows.append({"design": design, "model": mname, "term": nm,
                         "beta": fit.coef_[j], "ci_lo": lo, "ci_hi": hi,
                         "significant": sig, "n": len(s)})
        print()
R = pd.DataFrame(rows)
R.to_csv(DIR_TAB / "T26c_meta_regression.csv", index=False)

# ==================================================== 5. PERMUTATION TEST =====
banner("STEP 5 | PERMUTATION TEST OF THE CROP COEFFICIENT")
print("District gains are noisy, so the null")
print("distribution of the crop coefficient is built by permuting the crop")
print("label within district and refitting.\n")

for design in DESIGNS:
    s = M[(M.design == design) & (M.model == "ridge")].dropna(
        subset=COVS + ["gain"]).reset_index(drop=True)
    if len(s) < 50:
        continue
    X = s[COVS + ["is_primary"]].to_numpy(float)
    k = len(COVS)
    X[:, :k] = (X[:, :k] - X[:, :k].mean(0)) / X[:, :k].std(0)
    yv = s.gain.to_numpy(float)
    obs = LinearRegression().fit(X, yv).coef_[-1]

    null = np.empty(1000)
    for b in range(1000):
        Xp = X.copy()
        for did in s.district_id.unique():
            m = (s.district_id == did).to_numpy()
            Xp[m, -1] = rng.permutation(Xp[m, -1])
        null[b] = LinearRegression().fit(Xp, yv).coef_[-1]
    p = float((np.abs(null) >= abs(obs)).mean())
    print(f"  {design:7s} observed {obs:+.4f}   null mean {null.mean():+.4f}   "
          f"null sd {null.std():.4f}   two-sided p = {p:.4f}")

# ============================================================= 6. READING =====
banner("STEP 6 | READING")

key = R[R.term == f"is_{PRIMARY.lower()}"]
print(f"crop indicator significant in {int((key.significant == 'yes').sum())} "
      f"of {len(key)} specifications, positive in {int((key.beta > 0).sum())}")

rf = R[R.term == "rabi_fraction"]
nsig = int((rf.significant == "yes").sum())
print(f"rabi_fraction significant in {nsig} of {len(rf)}, "
      f"mean beta {rf.beta.mean():+.4f}")
if nsig >= 3 and (rf.beta < 0).all():
    print("  -> The gain falls as rabi cropping intensity rises, in the direction")
    print("     a supplementary-water reading predicts. Supporting evidence for")
    print("     the mechanism, though not a substitute for irrigation statistics.")
elif nsig == 0:
    print("  -> No relationship. Cropping intensity does not condition the gain,")
    print("     and the pre-registered irrigation test remains genuinely open.")
else:
    print("  -> Mixed. Report as suggestive and do not lean on it.")

print("\nother gradients:")
for t in ["aridity", "presow_sm", "depletion", "repro_temp"]:
    s = R[R.term == t]
    print(f"  {t:14s} significant in {int((s.significant == 'yes').sum())}/{len(s)}"
          f"   mean beta {s.beta.mean():+.4f}")

# ============================================================= 7. FIGURE =====
banner("STEP 7 | FIGURE")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
s = M[(M.design == "NESTED") & (M.model == "ridge")]
if s.empty:
    s = M[M.model == "ridge"]
for ax, xv, lab in zip(axes, ["rabi_fraction", "aridity", "depletion"],
                       ["rabi cropping intensity", "aridity (P/PET)",
                        "seasonal drawdown"]):
    for crop, col in [(PRIMARY, "#2166ac"), (CONTROL, "#d6604d")]:
        c = s[s.crop == crop].dropna(subset=[xv, "gain"])
        ax.scatter(c[xv], c.gain, s=14, alpha=.6, c=col, label=crop)
        if len(c) > 5:
            z = np.polyfit(c[xv].astype(float), c.gain.astype(float), 1)
            xs = np.linspace(c[xv].min(), c[xv].max(), 50)
            ax.plot(xs, np.polyval(z, xs), c=col, lw=2)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel(lab)
    ax.set_ylabel("skill gain from soil water")
    ax.legend(fontsize=7)
fig.suptitle("F26  Conditional analysis on the rabi-specific baseline", fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F26_conditional_rabi.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F26_conditional_rabi.png'}")

banner("SCRIPT 26 COMPLETE")
print("Done.")
