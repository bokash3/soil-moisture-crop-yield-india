"""
================================================================================
SCRIPT 19 - THE CONDITIONAL ANALYSIS      [tests H2b formally, and H3b, H3c]
Project : Conditional value of satellite soil moisture for crop yield prediction

WHAT IS ESTABLISHED
Beyond climate, atmospheric demand and the crop's own satellite-observed
canopy, root-zone soil water adds R2 +0.058 for stored-moisture chickpea and
nothing detectable for irrigated wheat, under nested validation, with two model
families agreeing. Redundancy with the vegetation index is 0.21-0.40 for
chickpea against 0.84-1.36 for wheat.

WHAT IS NOT YET ESTABLISHED
Those are two aggregate numbers on two crops. Comparing them is a description,
not a test: any difference between crops could be a difference between the
places each is grown. The title promises a CONDITIONAL result, so the value has
to be resolved across gradients rather than reported as a single average.

HOW THE TEST IS BUILT
Skill gain is computed separately for EVERY DISTRICT, from out-of-fold
predictions, as the share of that district's own variance that soil water
recovers:

      gain(d) = [ SSE_baseline(d) - SSE_with_soil(d) ] / SST(d)

Those 260 district-crop gains then become the response in a meta-regression on
district-level agro-hydrology: aridity, pre-sowing soil water, seasonal
drawdown, reproductive temperature, and a crop indicator.

WHY THIS TURNS H2b FROM DESCRIPTION INTO A TEST
With both crops pooled and the agro-hydrological covariates held constant, the
crop coefficient answers the question that matters: is the gain larger for the
stored-moisture crop THAN FOR THE IRRIGATED ONE GROWN UNDER COMPARABLE
CONDITIONS? That is a real test, and it can fail.

STATED PLAINLY: WHAT IS STILL MISSING
The pre-registered H2a is the continuous version - gain against irrigation
FRACTION, which varies within chickpea as well as between crops. Without the
irrigation data the crop indicator is a binary proxy for it. This is weaker,
and the paper must say so rather than present the proxy as the real thing.

Input   : data/processed/analysis_dataset_vi.csv
Outputs : outputs/tables/T19_*.csv, outputs/figures/F19_*.png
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
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
F_IN = ROOT / "data" / "processed" / "analysis_dataset_vi.csv"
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
VEG = ["evi_peak", "ndvi_integral", "ndvi_feb", "ndvi_amplitude"]
SOIL = ["w1_presow_sm_rootzone", "w3_repro_sm_rootzone", "sm_depletion"]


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
    """Out-of-fold predictions aligned to sub's row order (NaN where untested)."""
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
    raise SystemExit(f"Missing {F_IN}. Run script 17 first.")

df = pd.read_csv(F_IN)
need = CLIM + DEMAND + VEG + SOIL + [TARGET]
df = df.dropna(subset=need).reset_index(drop=True)

new = {}
for c in CLIM + DEMAND + VEG + SOIL:
    g = df.groupby(["district_id", "crop"])[c]
    sd = g.transform("std").replace(0, np.nan)
    new[f"z_{c}"] = (df[c] - g.transform("mean")) / sd
df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
df[list(new)] = df[list(new)].fillna(0.0)

rng0 = np.random.default_rng(SEED)
states = sorted(df.state.unique())
perm = rng0.permutation(len(states))
years = np.sort(df.year.unique())
edges = np.array_split(years, N_TBLOCK)
df = pd.concat([df, pd.DataFrame({
    "sblock": df.state.map({s: int(perm[i] % N_SBLOCK) for i, s in enumerate(states)}),
    "tblock": df.year.map({int(y): i for i, g in enumerate(edges) for y in g}),
}, index=df.index)], axis=1)

Z = lambda lst: [f"z_{c}" for c in lst]
BASE = Z(CLIM + DEMAND + VEG)
WITH_SOIL = Z(CLIM + DEMAND + VEG + SOIL)
print(f"rows {len(df)}   districts {df.district_id.nunique()}   "
      f"seasons {df.year.min()}-{df.year.max()}")
print(f"baseline {len(BASE)} features   with soil {len(WITH_SOIL)} features")

# ================================================= 2. PER-DISTRICT GAIN =======
banner("STEP 2 | SKILL GAIN, DISTRICT BY DISTRICT")
print("gain(d) = share of that district's own variance recovered by soil water\n")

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
                if sst <= 0:
                    continue
                gains.append({"design": design, "model": mname, "crop": crop,
                              "district_id": did, "state": g.state.iloc[0],
                              "n": len(g),
                              "gain": (g.e_base.sum() - g.e_soil.sum()) / sst})
        print(f"  {design:7s} {mname:5s} done  [{time.time() - t0:5.0f}s]")

G = pd.DataFrame(gains)
G.to_csv(DIR_TAB / "T19a_district_gains.csv", index=False)
print(f"\ndistrict-crop gain estimates: {len(G)}")
print(G.groupby(["design", "model", "crop"]).gain.describe()
      [["count", "mean", "50%", "std"]].round(4).to_string())

# =========================================== 3. DISTRICT AGRO-HYDROLOGY =======
banner("STEP 3 | DISTRICT-LEVEL GRADIENTS")

dist = (df.groupby(["district_id", "crop"])
        .agg(precip=("season_precip_mm", "mean"),
             pet=("season_pet_mm", "mean"),
             presow_sm=("w1_presow_sm_rootzone", "mean"),
             depletion=("sm_depletion", "mean"),
             repro_temp=("w3_repro_tmean_c", "mean"),
             evi=("evi_peak", "mean"))
        .reset_index())
dist["aridity"] = dist.precip / dist.pet.replace(0, np.nan)
print(dist[["aridity", "presow_sm", "depletion", "repro_temp"]]
      .describe().T[["mean", "std", "min", "max"]].round(3).to_string())

M = G.merge(dist, on=["district_id", "crop"], how="left")
M["is_primary"] = (M.crop == PRIMARY).astype(int)

# ============================================== 4. META-REGRESSION ============
banner("STEP 4 | META-REGRESSION OF GAIN ON GRADIENTS")
print("Response: per-district skill gain. Predictors standardised, so each")
print("coefficient is the change in gain per one standard deviation.\n")

COVS = ["aridity", "presow_sm", "depletion", "repro_temp"]
rows = []
rng = np.random.default_rng(SEED)

for design in DESIGNS:
    for mname in ("gbm", "ridge"):
        s = M[(M.design == design) & (M.model == mname)].dropna(
            subset=COVS + ["gain"]).reset_index(drop=True)
        if len(s) < 50:
            continue
        X = s[COVS + ["is_primary"]].to_numpy(float)
        X[:, :len(COVS)] = ((X[:, :len(COVS)] - X[:, :len(COVS)].mean(0))
                            / X[:, :len(COVS)].std(0))
        yv = s.gain.to_numpy(float)

        fit = LinearRegression().fit(X, yv)
        names = COVS + [f"is_{PRIMARY.lower()}"]

        # bootstrap over districts: a district contributes all its rows or none
        uniq = s.district_id.unique()
        by = {u: np.where(s.district_id.to_numpy() == u)[0] for u in uniq}
        boots = np.empty((N_BOOT, X.shape[1]))
        for b in range(N_BOOT):
            take = rng.choice(uniq, size=len(uniq), replace=True)
            idx = np.concatenate([by[u] for u in take])
            boots[b] = LinearRegression().fit(X[idx], yv[idx]).coef_

        print(f"--- {design}, {mname}  (n={len(s)} district-crop units) ---")
        for j, nm in enumerate(names):
            lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
            sig = "yes" if (lo > 0 or hi < 0) else "no"
            print(f"  {nm:18s} beta = {fit.coef_[j]:+.4f}  "
                  f"[{lo:+.4f}, {hi:+.4f}]  sig: {sig}")
            rows.append({"design": design, "model": mname, "term": nm,
                         "beta": fit.coef_[j], "ci_lo": lo, "ci_hi": hi,
                         "significant": sig, "n": len(s)})
        print(f"  intercept          {fit.intercept_:+.4f}\n")

R = pd.DataFrame(rows)
R.to_csv(DIR_TAB / "T19b_meta_regression.csv", index=False)

# =============================================================== 5. READ ======
banner("STEP 5 | WHAT THE COEFFICIENTS SAY")

key = R[R.term == f"is_{PRIMARY.lower()}"]
n_sig = int((key.significant == "yes").sum())
print(f"crop indicator significant in {n_sig} of {len(key)} specifications")
if n_sig == len(key) and (key.beta > 0).all():
    print(f"  -> H2b holds as a TEST, not just a description: with aridity,")
    print(f"     pre-sowing water, drawdown and temperature held constant, the")
    print(f"     gain is still larger for {PRIMARY} than for {CONTROL}.")
elif n_sig == 0:
    print("  -> The crop difference does not survive once agro-hydrology is")
    print("     controlled. That would mean the earlier contrast reflected WHERE")
    print("     each crop is grown rather than HOW it is watered - an important")
    print("     negative result that must be reported as such.")
else:
    print("  -> Mixed across specifications. Report all of them and treat the")
    print("     crop difference as suggestive rather than established.")

print("\nagro-hydrological gradients:")
for term in COVS:
    s = R[R.term == term]
    ns = int((s.significant == "yes").sum())
    print(f"  {term:12s} significant in {ns}/{len(s)}   "
          f"mean beta {s.beta.mean():+.4f}")
print("\nA positive aridity coefficient would mean soil water helps MORE in")
print("wetter districts; a negative one, more in drier districts. The stored-")
print("moisture mechanism predicts the gain concentrates where water storage,")
print("not rainfall during the season, sets the outcome.")

# ============================================================= 6. FIGURE ======
banner("STEP 6 | FIGURE")
fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
s = M[(M.design == "NESTED") & (M.model == "ridge")]
if s.empty:
    s = M[M.model == "ridge"]
for ax, xv, lab in zip(axes, ["aridity", "presow_sm", "depletion"],
                       ["aridity (P/PET)", "pre-sowing soil water",
                        "seasonal drawdown"]):
    for crop, col in [(PRIMARY, "#2166ac"), (CONTROL, "#d6604d")]:
        c = s[s.crop == crop]
        ax.scatter(c[xv], c.gain, s=14, alpha=.6, c=col, label=crop)
        if len(c) > 5:
            z = np.polyfit(c[xv].astype(float), c.gain.astype(float), 1)
            xs = np.linspace(c[xv].min(), c[xv].max(), 50)
            ax.plot(xs, np.polyval(z, xs), c=col, lw=2)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xlabel(lab)
    ax.set_ylabel("skill gain from soil water")
    ax.legend(fontsize=7)
fig.suptitle("F19  Where does soil water add skill? District-level gain "
             "against agro-hydrology", fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F19_conditional.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F19_conditional.png'}")

banner("SCRIPT 19 COMPLETE")
print("Done.")
