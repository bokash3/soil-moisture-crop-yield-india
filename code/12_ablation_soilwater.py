"""
================================================================================
SCRIPT 12 - INCREMENTAL ABLATION: DOES SOIL WATER ADD SKILL?   [tests H1, H2b]
Project : Conditional value of satellite soil moisture for crop yield prediction

THE QUESTION
Does soil water information improve prediction of yield anomalies beyond a
strong climate baseline - and is any gain larger for the stored-moisture crop
than for the irrigated control, as a water-limitation mechanism requires?

THE FEATURE BLOCKS, BUILT CUMULATIVELY
  A  CLIMATE   temperature, rainfall, radiation, humidity, VPD, thermal indices
  B  + DEMAND  potential evaporation and climatic water deficit
  C  + SOIL    ERA5-Land soil water by layer, root-zone mean, seasonal drawdown
  D  + STRESS  actual evaporation and the evaporative stress ratio

The quantity the study turns on is C minus B: what soil water adds once the
model already knows the rainfall AND the atmospheric demand. Comparing against
A alone would overstate the gain, because part of what soil water carries is
simply evaporative demand.

WHY ERA5-LAND SOIL WATER IS THE RIGHT FIRST TEST
It contains NO satellite soil-moisture observation; it is rainfall routed
through a land surface model. If block C beats block B here, soil-water state
carries information beyond rainfall and demand as accounting variables. What it
cannot yet show is whether SATELLITE soil moisture adds anything further - that
is the next stage, and this run is the baseline it will be measured against.

INFERENCE
Skill differences are tested with a spatial block bootstrap that resamples
DISTRICTS, not rows. Rows within a district are not independent, so a naive
bootstrap would report intervals several times too narrow.

Input   : data/processed/analysis_dataset.csv
Outputs : outputs/tables/T12_*.csv, outputs/figures/F12_*.png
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

# ------------------------------------------------------------------ CONFIG ---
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

CLIMATE = ["tmean_c", "tmax_c", "tmin_c", "trange_c", "precip_mm",
           "srad_mj_day", "rh_pct", "vpd_mean_kpa", "vpd_max_kpa",
           "gdd", "heat_excess"]
DEMAND = ["pet_mm", "water_deficit_mm"]
SOIL = ["swvl1", "swvl2", "swvl3", "swvl4", "sm_rootzone"]
STRESS = ["aet_mm", "esr"]
EXTRA_SOIL = ["sm_depletion", "sm_depletion_frac"]

rng = np.random.default_rng(SEED)


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


def pick(cols, stems, extras=()):
    """Columns whose name ends in one of the stems, plus named extras."""
    out = [c for c in cols if any(c.endswith("_" + s) for s in stems)]
    out += [c for c in extras if c in cols]
    return sorted(set(out))


def gbm():
    return HistGradientBoostingRegressor(
        max_depth=4, max_iter=300, learning_rate=0.05, min_samples_leaf=25,
        l2_regularization=1.0, early_stopping=False, random_state=SEED)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def run_cv(sub, feats, design, model_fn):
    """Return out-of-fold truth, predictions and district labels."""
    X, y = sub[feats].to_numpy(float), sub[TARGET].to_numpy(float)
    d = sub["district_id"].to_numpy()
    yt, yp, dd = [], [], []

    if design == "RANDOM":
        idx = rng.permutation(len(sub))
        folds = np.array_split(idx, 5)
        splits = [(np.concatenate([folds[j] for j in range(5) if j != k]), folds[k])
                  for k in range(5)]
        splits = [(np.isin(np.arange(len(sub)), tr), np.isin(np.arange(len(sub)), te))
                  for tr, te in splits]
    elif design == "LOYO":
        splits = [((sub.year != y0).to_numpy(), (sub.year == y0).to_numpy())
                  for y0 in np.sort(sub.year.unique())]
    elif design == "LOSO":
        splits = [((sub.state != s).to_numpy(), (sub.state == s).to_numpy())
                  for s in sorted(sub.state.unique())]
    else:  # NESTED
        splits = [(((sub.sblock != a) & (sub.tblock != b)).to_numpy(),
                   ((sub.sblock == a) & (sub.tblock == b)).to_numpy())
                  for a in range(N_SBLOCK) for b in range(N_TBLOCK)]

    for tr, te in splits:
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


def boot_delta(y, p_lo, p_hi, dists, n=N_BOOT):
    """Spatial block bootstrap of the R2 difference between two predictions.

    Districts are resampled with replacement and every row of a chosen district
    travels with it, which respects the fact that rows within a district are
    not independent observations.
    """
    uniq = np.unique(dists)
    by = {u: np.where(dists == u)[0] for u in uniq}
    out = np.empty(n)
    for b in range(n):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[u] for u in take])
        out[b] = r2_score(y[idx], p_hi[idx]) - r2_score(y[idx], p_lo[idx])
    return out


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD AND BUILD BLOCKS")
if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 11 first.")

df = pd.read_csv(F_IN)
df = df[df[TARGET].notna()].reset_index(drop=True)
cols = list(df.columns)

blocks = {}
blocks["A_climate"] = pick(cols, CLIMATE)
blocks["B_demand"] = blocks["A_climate"] + pick(cols, DEMAND)
blocks["C_soil"] = blocks["B_demand"] + pick(cols, SOIL, EXTRA_SOIL)
blocks["D_stress"] = blocks["C_soil"] + pick(cols, STRESS)

print(f"rows {len(df)}   districts {df.district_id.nunique()}   "
      f"states {df.state.nunique()}   seasons {df.year.nunique()}")
for k, v in blocks.items():
    print(f"  {k:12s} {len(v):3d} features")
missing = [c for c in blocks['D_stress'] if c not in df.columns]
if missing:
    print(f"!! not found: {missing}")

# spatial and temporal blocks for the nested design
states = sorted(df.state.unique())
perm = rng.permutation(len(states))
years = np.sort(df.year.unique())
edges = np.array_split(years, N_TBLOCK)
df = pd.concat([df, pd.DataFrame({
    "sblock": df.state.map({s: int(perm[i] % N_SBLOCK) for i, s in enumerate(states)}),
    "tblock": df.year.map({int(y): i for i, g in enumerate(edges) for y in g}),
}, index=df.index)], axis=1)
print(f"\nspatial blocks {N_SBLOCK} (states grouped)   temporal blocks {N_TBLOCK}: "
      f"{[f'{g.min()}-{g.max()}' for g in edges]}")

# ========================================================== 2. ABLATION =======
banner("STEP 2 | ABLATION UNDER FOUR VALIDATION DESIGNS")
print("Primary design is NESTED; the others are shown to expose optimism.\n")

DESIGNS = ["RANDOM", "LOYO", "LOSO", "NESTED"]
MODELS = {"gbm": gbm, "ridge": ridge}

rows, preds = [], {}
t0 = time.time()
for crop in (PRIMARY, CONTROL):
    sub = df[df.crop == crop].reset_index(drop=True)
    print(f"{crop}  (n={len(sub)}, districts={sub.district_id.nunique()})")
    for mname, mfn in MODELS.items():
        for design in DESIGNS:
            line = []
            for bname, feats in blocks.items():
                res = run_cv(sub, feats, design, mfn)
                if res is None:
                    continue
                y, p, d = res
                rows.append({"crop": crop, "model": mname, "design": design,
                             "block": bname, "n_feat": len(feats), "n": len(y),
                             "r2": r2_score(y, p), "mae": mean_absolute_error(y, p)})
                preds[(crop, mname, design, bname)] = (y, p, d)
                line.append(f"{bname.split('_')[0]}={r2_score(y, p):6.3f}")
            print(f"  {mname:5s} {design:7s} " + "  ".join(line) +
                  f"   [{time.time() - t0:5.0f}s]")
    print()

res = pd.DataFrame(rows)
res.to_csv(DIR_TAB / "T12a_ablation.csv", index=False)

# ==================================================== 3. THE KEY CONTRAST =====
banner("STEP 3 | C MINUS B: WHAT SOIL WATER ADDS BEYOND CLIMATE AND DEMAND")
print("Confidence intervals from a spatial block bootstrap over districts.\n")

deltas = []
for crop in (PRIMARY, CONTROL):
    for mname in MODELS:
        for design in DESIGNS:
            k_lo = (crop, mname, design, "B_demand")
            k_hi = (crop, mname, design, "C_soil")
            if k_lo not in preds or k_hi not in preds:
                continue
            y, p_lo, d = preds[k_lo]
            _, p_hi, _ = preds[k_hi]
            obs = r2_score(y, p_hi) - r2_score(y, p_lo)
            bs = boot_delta(y, p_lo, p_hi, d)
            lo, hi = np.percentile(bs, [2.5, 97.5])
            sig = "yes" if (lo > 0 or hi < 0) else "no"
            deltas.append({"crop": crop, "model": mname, "design": design,
                           "delta_r2": obs, "ci_lo": lo, "ci_hi": hi,
                           "p_gt0": float((bs > 0).mean()), "significant": sig})
            if design == "NESTED":
                print(f"  {crop:9s} {mname:5s} {design:7s} "
                      f"dR2 = {obs:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  "
                      f"significant: {sig}")

dl = pd.DataFrame(deltas)
dl.to_csv(DIR_TAB / "T12b_delta_soilwater.csv", index=False)

print("\nall designs (dR2):")
print(dl.pivot_table(index=["crop", "model"], columns="design",
                     values="delta_r2").round(4).to_string())

# ======================================================= 4. H2b CONTRAST ======
banner("STEP 4 | IS THE GAIN LARGER FOR THE STORED-MOISTURE CROP?   [H2b]")

for mname in MODELS:
    for design in ["NESTED", "LOYO"]:
        a = dl[(dl.crop == PRIMARY) & (dl.model == mname) & (dl.design == design)]
        b = dl[(dl.crop == CONTROL) & (dl.model == mname) & (dl.design == design)]
        if a.empty or b.empty:
            continue
        da, db = float(a.delta_r2.iloc[0]), float(b.delta_r2.iloc[0])
        print(f"  {mname:5s} {design:7s}  {PRIMARY} {da:+.4f}   "
              f"{CONTROL} {db:+.4f}   difference {da - db:+.4f}")

print("\nCAUTION. These two numbers come from different models on different")
print("crops, so their difference is not yet a test. The formal version of H2b")
print("is the continuous one agreed in stage 4: regress district-level skill")
print("gain on irrigation fraction across crops. That needs the irrigation")
print("data, and is the next experiment, not this one.")

# ============================================================= 5. FIGURE ======
banner("STEP 5 | FIGURE")

fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
for ax, crop in zip(axes, (PRIMARY, CONTROL)):
    sub = res[(res.crop == crop) & (res.model == "gbm")]
    order = list(blocks)
    for design in DESIGNS:
        s = sub[sub.design == design].set_index("block").reindex(order)
        ax.plot(range(len(order)), s.r2, "o-", label=design)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([b.split("_")[1] for b in order])
    ax.set_xlabel("cumulative feature block")
    ax.set_ylabel("R2")
    ax.set_title(crop, fontsize=10)
    ax.legend(fontsize=7)
fig.suptitle("F12  Incremental skill by feature block and validation design "
             "(gradient boosting)", fontsize=10)
fig.tight_layout()
fig.savefig(DIR_FIG / "F12_ablation.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F12_ablation.png'}")

banner("SCRIPT 12 COMPLETE")
print("Done.")
