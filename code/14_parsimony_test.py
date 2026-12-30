"""
================================================================================
SCRIPT 14 - HOW MANY FEATURES? PARSIMONY UNDER NESTED VALIDATION
Project : Conditional value of satellite soil moisture for crop yield prediction

WHERE THIS RUN STARTS FROM
Script 13 established two things. Within-district anomalies are the right
predictor representation: they turned nested-design R2 from negative to
positive for both crops. And soil water adds significant skill beyond climate
and atmospheric demand under that representation.

But absolute skill is still low - about 0.03 to 0.05 under nested validation.
With 102 predictors and roughly 3,600 observations per crop, the most likely
cause is variance, not absence of signal: the model spends its capacity on
noise directions it cannot possibly estimate from thirty seasons.

WHAT IS TESTED
Three predictor sets of decreasing size, all in the anomaly representation:

  FULL     102  every derived variable in every window
  COMPACT   ~27  six agronomically motivated variables per phenological window
  MINIMAL   ~10  one variable per process, in the window where it should matter

WHY THE SETS ARE CHOSEN A PRIORI
They are defined by crop physiology before any result is seen, not selected by
their performance. Choosing features by cross-validated skill and then
reporting that same skill is a well-known way to manufacture a result; fixing
the sets in advance avoids it entirely. Any later data-driven selection would
have to sit inside the training folds.

WHAT A GOOD OUTCOME LOOKS LIKE
If parsimony is the issue, COMPACT should beat FULL under NESTED while being
no better, or worse, under RANDOM - because random splitting rewards the extra
capacity that nested validation punishes.

Input   : data/processed/analysis_dataset.csv
Outputs : outputs/tables/T14_*.csv, outputs/figures/F14_*.png
================================================================================
"""

from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score, mean_absolute_error
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
F_IN = ROOT / "data" / "processed" / "analysis_dataset.csv"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_FIG = ROOT / "outputs" / "figures"
for d in (DIR_TAB, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

TARGET = "anom_rel_spl"
PRIMARY, CONTROL = "CHICKPEA", "WHEAT"
SEED = 42
N_BOOT = 600
N_SBLOCK, N_TBLOCK = 5, 6
MIN_TEST = 25
DESIGNS = ["RANDOM", "LOYO", "NESTED"]
WINDOWS = ["w1_presow", "w2_veg", "w3_repro", "w4_matur"]

# Six variables per window: thermal level, thermal stress, water supply,
# atmospheric demand, soil water state, and realised stress.
COMPACT_VARS = ["tmean_c", "heat_excess", "precip_mm",
                "vpd_max_kpa", "sm_rootzone", "esr"]

ALL_STEMS = ["tmean_c", "tmax_c", "tmin_c", "trange_c", "precip_mm",
             "srad_mj_day", "rh_pct", "vpd_mean_kpa", "vpd_max_kpa",
             "gdd", "heat_excess", "pet_mm", "water_deficit_mm",
             "swvl1", "swvl2", "swvl3", "swvl4", "sm_rootzone",
             "aet_mm", "esr"]
SOIL_STEMS = ["swvl1", "swvl2", "swvl3", "swvl4", "sm_rootzone"]
EXTRA_SOIL = ["sm_depletion", "sm_depletion_frac"]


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
    n = len(sub)
    if design == "RANDOM":
        order = np.random.default_rng(SEED).permutation(n)
        folds = np.array_split(order, 5)
        out = []
        for k in range(5):
            te = np.zeros(n, bool)
            te[folds[k]] = True
            out.append((~te, te))
        return out
    if design == "LOYO":
        return [((sub.year != y).to_numpy(), (sub.year == y).to_numpy())
                for y in np.sort(sub.year.unique())]
    return [(((sub.sblock != a) & (sub.tblock != b)).to_numpy(),
             ((sub.sblock == a) & (sub.tblock == b)).to_numpy())
            for a in range(N_SBLOCK) for b in range(N_TBLOCK)]


def run_cv(sub, feats, design, model_fn):
    X, y = sub[feats].to_numpy(float), sub[TARGET].to_numpy(float)
    d = sub["district_id"].to_numpy()
    yt, yp, dd = [], [], []
    for tr, te in make_splits(sub, design):
        if te.sum() < MIN_TEST or tr.sum() < 200:
            continue
        m = model_fn()
        m.fit(X[tr], y[tr])
        yp.append(m.predict(X[te]))
        yt.append(y[te])
        dd.append(d[te])
    if not yt:
        return None
    return np.concatenate(yt), np.concatenate(yp), np.concatenate(dd)


def boot_delta(y, p_lo, p_hi, dists, n=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    uniq = np.unique(dists)
    by = {u: np.where(dists == u)[0] for u in uniq}
    out = np.empty(n)
    for b in range(n):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[u] for u in take])
        out[b] = r2_score(y[idx], p_hi[idx]) - r2_score(y[idx], p_lo[idx])
    return out


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD AND REBUILD ANOMALY PREDICTORS")
if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 11 first.")

df = pd.read_csv(F_IN)
df = df[df[TARGET].notna()].reset_index(drop=True)

abs_cols = sorted({c for c in df.columns
                   if any(c.endswith("_" + s) for s in ALL_STEMS)}
                  | {c for c in EXTRA_SOIL if c in df.columns})
anom = {}
for c in abs_cols:
    g = df.groupby("district_id")[c]
    sd = g.transform("std").replace(0, np.nan)
    anom[f"z_{c}"] = (df[c] - g.transform("mean")) / sd
df = pd.concat([df, pd.DataFrame(anom, index=df.index)], axis=1)
df[list(anom)] = df[list(anom)].fillna(0.0)

rng0 = np.random.default_rng(SEED)
states = sorted(df.state.unique())
perm = rng0.permutation(len(states))
years = np.sort(df.year.unique())
edges = np.array_split(years, N_TBLOCK)
df = pd.concat([df, pd.DataFrame({
    "sblock": df.state.map({s: int(perm[i] % N_SBLOCK) for i, s in enumerate(states)}),
    "tblock": df.year.map({int(y): i for i, g in enumerate(edges) for y in g}),
}, index=df.index)], axis=1)

print(f"rows {len(df)}   districts {df.district_id.nunique()}   "
      f"anomaly predictors available {len(anom)}")

# ========================================================= 2. FEATURE SETS ====
banner("STEP 2 | THE THREE PREDICTOR SETS")


def zc(name):
    return f"z_{name}" if f"z_{name}" in df.columns else None


def clean(lst):
    return [c for c in lst if c is not None]


SETS = {}

full_clim = clean([zc(f"{w}_{s}") for w in WINDOWS + ["season"] for s in ALL_STEMS
                   if s not in SOIL_STEMS])
full_soil = clean([zc(f"{w}_{s}") for w in WINDOWS + ["season"] for s in SOIL_STEMS]
                  + [zc(c) for c in EXTRA_SOIL])
SETS["FULL"] = {"B": full_clim, "C": full_clim + full_soil}

comp_clim = clean([zc(f"{w}_{s}") for w in WINDOWS
                   for s in COMPACT_VARS if s != "sm_rootzone"])
comp_soil = clean([zc(f"{w}_sm_rootzone") for w in WINDOWS] + [zc("sm_depletion")])
SETS["COMPACT"] = {"B": comp_clim, "C": comp_clim + comp_soil}

# One variable per process, in the window where physiology says it matters:
# heat at grain filling, water supply through the season, demand at flowering.
min_clim = clean([zc("w4_matur_heat_excess"), zc("w3_repro_tmean_c"),
                  zc("season_precip_mm"), zc("w3_repro_vpd_max_kpa"),
                  zc("season_esr")])
min_soil = clean([zc("w1_presow_sm_rootzone"), zc("w3_repro_sm_rootzone"),
                  zc("sm_depletion")])
SETS["MINIMAL"] = {"B": min_clim, "C": min_clim + min_soil}

for name, b in SETS.items():
    print(f"  {name:8s} B(climate+demand)={len(b['B']):3d}   "
          f"C(+soil water)={len(b['C']):3d}   "
          f"obs per feature in C = {3600 / max(len(b['C']), 1):5.1f}")

print("\nMINIMAL set, in full:")
for c in SETS["MINIMAL"]["C"]:
    print(f"    {c}")

# =========================================================== 3. EXPERIMENT ====
banner("STEP 3 | SKILL BY PREDICTOR SET")
print("Watch the NESTED rows: that is the honest estimate.\n")

rows, preds = [], {}
t0 = time.time()
for crop in (PRIMARY, CONTROL):
    sub = df[df.crop == crop].reset_index(drop=True)
    print(f"{crop}  (n={len(sub)})")
    for sname, blocks in SETS.items():
        for mname, mfn in {"gbm": gbm, "ridge": ridge}.items():
            for design in DESIGNS:
                line = []
                for bname, feats in blocks.items():
                    res = run_cv(sub, feats, design, mfn)
                    if res is None:
                        continue
                    y, p, d = res
                    rows.append({"crop": crop, "set": sname, "model": mname,
                                 "design": design, "block": bname,
                                 "n_feat": len(feats), "r2": r2_score(y, p),
                                 "mae": mean_absolute_error(y, p)})
                    preds[(crop, sname, mname, design, bname)] = (y, p, d)
                    line.append(f"{bname}={r2_score(y, p):6.3f}")
                print(f"  {sname:8s} {mname:5s} {design:7s} " + "  ".join(line) +
                      f"   [{time.time() - t0:5.0f}s]")
    print()

res = pd.DataFrame(rows)
res.to_csv(DIR_TAB / "T14a_feature_set_skill.csv", index=False)

# ============================================================ 4. SUMMARY ======
banner("STEP 4 | DOES PARSIMONY HELP WHERE IT SHOULD?")

piv = res[res.block == "C"].pivot_table(index=["crop", "model", "design"],
                                        columns="set", values="r2").round(4)
piv = piv[[c for c in ["FULL", "COMPACT", "MINIMAL"] if c in piv.columns]]
print("R2 of the full soil-water model (block C):")
print(piv.to_string())

print("\nchange relative to FULL:")
for s in ["COMPACT", "MINIMAL"]:
    if s in piv.columns:
        print(f"  {s:8s} " + "  ".join(
            f"{d}={piv.xs(d, level='design')[s].mean() - piv.xs(d, level='design')['FULL'].mean():+.4f}"
            for d in DESIGNS))
print("\nParsimony helping under NESTED while not helping under RANDOM is the")
print("signature of variance, not bias: the extra features were fitting noise.")

# ================================================= 5. SOIL-WATER CONTRAST =====
banner("STEP 5 | C MINUS B BY PREDICTOR SET   [H1 and H2b]")

deltas = []
for crop in (PRIMARY, CONTROL):
    for sname in SETS:
        for mname in ("gbm", "ridge"):
            for design in DESIGNS:
                k_lo = (crop, sname, mname, design, "B")
                k_hi = (crop, sname, mname, design, "C")
                if k_lo not in preds or k_hi not in preds:
                    continue
                y, p_lo, d = preds[k_lo]
                _, p_hi, _ = preds[k_hi]
                obs = r2_score(y, p_hi) - r2_score(y, p_lo)
                bs = boot_delta(y, p_lo, p_hi, d)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                deltas.append({"crop": crop, "set": sname, "model": mname,
                               "design": design, "delta_r2": obs,
                               "ci_lo": lo, "ci_hi": hi,
                               "significant": "yes" if (lo > 0 or hi < 0) else "no"})
dl = pd.DataFrame(deltas)
dl.to_csv(DIR_TAB / "T14b_delta_soilwater.csv", index=False)

for sname in SETS:
    print(f"\n{sname}, NESTED:")
    s = dl[(dl["set"] == sname) & (dl.design == "NESTED")]
    for _, r in s.iterrows():
        print(f"  {r.crop:9s} {r.model:5s}  dR2 = {r.delta_r2:+.4f}  "
              f"95% CI [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  sig: {r.significant}")

banner("STEP 6 | CHICKPEA MINUS WHEAT, NESTED")
for sname in SETS:
    for mname in ("gbm", "ridge"):
        a = dl[(dl["set"] == sname) & (dl.model == mname) &
               (dl.design == "NESTED") & (dl.crop == PRIMARY)]
        b = dl[(dl["set"] == sname) & (dl.model == mname) &
               (dl.design == "NESTED") & (dl.crop == CONTROL)]
        if a.empty or b.empty:
            continue
        print(f"  {sname:8s} {mname:5s}  {PRIMARY} {float(a.delta_r2.iloc[0]):+.4f}  "
              f"{CONTROL} {float(b.delta_r2.iloc[0]):+.4f}  "
              f"ratio {float(a.delta_r2.iloc[0]) / max(float(b.delta_r2.iloc[0]), 1e-6):5.2f}")
print("\nStill a description, not a test. The formal H2a is the continuous")
print("version: regress district-level skill gain on irrigation fraction.")

# ============================================================= 7. FIGURE =====
banner("STEP 7 | FIGURE")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
order = ["FULL", "COMPACT", "MINIMAL"]
for ax, crop in zip(axes, (PRIMARY, CONTROL)):
    s = res[(res.crop == crop) & (res.model == "gbm") & (res.block == "C")]
    for design in DESIGNS:
        v = s[s.design == design].set_index("set").reindex(order)
        ax.plot(range(len(order)), v.r2, "o-", label=design)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order)
    ax.set_title(crop, fontsize=10)
    ax.set_xlabel("predictor set")
    ax.legend(fontsize=7)
axes[0].set_ylabel("R2 (block C)")
fig.suptitle("F14  Skill against predictor-set size, by validation design",
             fontsize=10)
fig.tight_layout()
fig.savefig(DIR_FIG / "F14_parsimony.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F14_parsimony.png'}")

banner("SCRIPT 14 COMPLETE")
print("Done.")
