"""
================================================================================
SCRIPT 13 - ABSOLUTE CLIMATE OR CLIMATE ANOMALIES?
Project : Conditional value of satellite soil moisture for crop yield prediction

WHY THIS RUN EXISTS
Script 12 returned R2 near 0.22 under random splitting and NEGATIVE R2 under
nested spatio-temporal validation, for every feature block and both crops. A
negative R2 means the model did worse than predicting the test-set mean. That
pattern is not a weak signal; it is the signature of a mis-specified predictor
representation.

THE DIAGNOSIS
The target is a WITHIN-DISTRICT anomaly: by construction it has mean zero in
every district. The predictors were ABSOLUTE climate values, which decompose
into a district climatology plus a year-to-year deviation:

      X(i,t)  =  climatology(i)  +  anomaly(i,t)

Only the second term can explain a zero-mean-by-construction target. The first
term is a 130-way district fingerprint. Under random splitting the model
memorises that fingerprint - rows of the same district sit in both train and
test - which manufactures the apparent 0.22. Under nested validation the test
district was never seen, the memorised mapping does not transfer, and applying
it actively hurts, which is why R2 goes below zero.

THE FIX BEING TESTED
Re-express every predictor as its within-district anomaly, so the model is
given the year-to-year deviation the target is defined on.

WHY THIS IS NOT LEAKAGE
The transformation uses only PREDICTOR data. A district's climatology comes
from ERA5-Land, which is available for any district in any year without
knowing a single yield value. No information about the target crosses from
test to train. This is stated explicitly.

ALSO FIXED HERE
Script 12's random-split folds were drawn from a shared generator, so each
feature block received DIFFERENT folds. The block-to-block differences under
RANDOM were therefore comparing misaligned rows, which is why that column
showed an impossible -0.44. Folds are now deterministic and identical across
blocks. The LOYO, LOSO and NESTED columns were unaffected: their folds were
already defined by sorted years, states and blocks.

Input   : data/processed/analysis_dataset.csv
Outputs : outputs/tables/T13_*.csv, outputs/figures/F13_*.png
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
from sklearn.metrics import r2_score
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
DESIGNS = ["RANDOM", "LOYO", "NESTED"]

CLIMATE = ["tmean_c", "tmax_c", "tmin_c", "trange_c", "precip_mm",
           "srad_mj_day", "rh_pct", "vpd_mean_kpa", "vpd_max_kpa",
           "gdd", "heat_excess"]
DEMAND = ["pet_mm", "water_deficit_mm"]
SOIL = ["swvl1", "swvl2", "swvl3", "swvl4", "sm_rootzone"]
STRESS = ["aet_mm", "esr"]
EXTRA_SOIL = ["sm_depletion", "sm_depletion_frac"]


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


def pick(cols, stems, extras=()):
    out = [c for c in cols if any(c.endswith("_" + s) for s in stems)]
    out += [c for c in extras if c in cols]
    return sorted(set(out))


def gbm():
    return HistGradientBoostingRegressor(
        max_depth=4, max_iter=300, learning_rate=0.05, min_samples_leaf=25,
        l2_regularization=1.0, early_stopping=False, random_state=SEED)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def make_splits(sub, design):
    """Deterministic train/test masks. Identical across feature blocks."""
    n = len(sub)
    if design == "RANDOM":
        # seeded locally so every block receives exactly the same folds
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
    if design == "LOSO":
        return [((sub.state != s).to_numpy(), (sub.state == s).to_numpy())
                for s in sorted(sub.state.unique())]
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
    """Spatial block bootstrap over districts of the R2 difference."""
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
banner("STEP 1 | LOAD")
if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 11 first.")

df = pd.read_csv(F_IN)
df = df[df[TARGET].notna()].reset_index(drop=True)
print(f"rows {len(df)}   districts {df.district_id.nunique()}   "
      f"states {df.state.nunique()}   seasons {df.year.nunique()}")

abs_cols = sorted(set(
    pick(df.columns, CLIMATE) + pick(df.columns, DEMAND)
    + pick(df.columns, SOIL, EXTRA_SOIL) + pick(df.columns, STRESS)))
print(f"absolute predictors : {len(abs_cols)}")

rng0 = np.random.default_rng(SEED)
states = sorted(df.state.unique())
perm = rng0.permutation(len(states))
years = np.sort(df.year.unique())
edges = np.array_split(years, N_TBLOCK)
df = pd.concat([df, pd.DataFrame({
    "sblock": df.state.map({s: int(perm[i] % N_SBLOCK) for i, s in enumerate(states)}),
    "tblock": df.year.map({int(y): i for i, g in enumerate(edges) for y in g}),
}, index=df.index)], axis=1)

# ================================================ 2. ANOMALY TRANSFORM ========
banner("STEP 2 | BUILD WITHIN-DISTRICT CLIMATE ANOMALIES")

anom = {}
for c in abs_cols:
    g = df.groupby("district_id")[c]
    mu = g.transform("mean")
    sd = g.transform("std").replace(0, np.nan)
    anom[f"z_{c}"] = (df[c] - mu) / sd
df = pd.concat([df, pd.DataFrame(anom, index=df.index)], axis=1)
z_cols = list(anom)
print(f"anomaly predictors  : {len(z_cols)}  (district z-scores)")

chk = df.groupby("district_id")[z_cols[:3]].mean().abs().max().max()
print(f"largest district mean of any z-score: {chk:.2e}  (should be ~0)")
print("\nHow much of each predictor's variance is district identity rather")
print("than year-to-year variation:")
for c in abs_cols[:6]:
    tot = df[c].var()
    between = df.groupby("district_id")[c].transform("mean").var()
    print(f"  {c:32s} {100 * between / tot:5.1f}% between-district")

# ============================================================ 3. BLOCKS ======
banner("STEP 3 | FEATURE BLOCKS IN BOTH REPRESENTATIONS")

def build(prefix, cols):
    b = {}
    b["A_climate"] = [prefix + c for c in pick(cols, CLIMATE)]
    b["B_demand"] = b["A_climate"] + [prefix + c for c in pick(cols, DEMAND)]
    b["C_soil"] = b["B_demand"] + [prefix + c for c in pick(cols, SOIL, EXTRA_SOIL)]
    b["D_stress"] = b["C_soil"] + [prefix + c for c in pick(cols, STRESS)]
    return b

REPS = {"absolute": build("", abs_cols), "anomaly": build("z_", abs_cols)}
for rep, b in REPS.items():
    print(f"  {rep:9s} " + "  ".join(f"{k.split('_')[0]}={len(v)}" for k, v in b.items()))

df[z_cols] = df[z_cols].fillna(0.0)

# ========================================================== 4. EXPERIMENT ====
banner("STEP 4 | ABLATION UNDER BOTH REPRESENTATIONS")
print("If the diagnosis is right, 'anomaly' should hold up under NESTED where")
print("'absolute' collapsed, and should NOT gain much under RANDOM.\n")

rows, preds = [], {}
t0 = time.time()
for crop in (PRIMARY, CONTROL):
    sub = df[df.crop == crop].reset_index(drop=True)
    print(f"{crop}  (n={len(sub)})")
    for rep, blocks in REPS.items():
        for mname, mfn in {"gbm": gbm, "ridge": ridge}.items():
            for design in DESIGNS:
                line = []
                for bname, feats in blocks.items():
                    res = run_cv(sub, feats, design, mfn)
                    if res is None:
                        continue
                    y, p, d = res
                    rows.append({"crop": crop, "rep": rep, "model": mname,
                                 "design": design, "block": bname,
                                 "r2": r2_score(y, p), "n": len(y)})
                    preds[(crop, rep, mname, design, bname)] = (y, p, d)
                    line.append(f"{bname.split('_')[0]}={r2_score(y, p):6.3f}")
                print(f"  {rep:9s} {mname:5s} {design:7s} " + "  ".join(line) +
                      f"   [{time.time() - t0:5.0f}s]")
    print()

res = pd.DataFrame(rows)
res.to_csv(DIR_TAB / "T13a_representation_ablation.csv", index=False)

# ========================================================= 5. COMPARISON =====
banner("STEP 5 | DID THE REPRESENTATION FIX TRANSFERABILITY?")

piv = res.pivot_table(index=["crop", "model", "design"], columns=["rep", "block"],
                      values="r2").round(3)
print(piv.to_string())

print("\nbest block per crop, model and design:")
best = (res.loc[res.groupby(["crop", "model", "design", "rep"]).r2.idxmax()]
        [["crop", "model", "design", "rep", "block", "r2"]])
print(best.pivot_table(index=["crop", "model", "design"], columns="rep",
                       values="r2").round(3).to_string())

# ==================================================== 6. SOIL WATER DELTA ====
banner("STEP 6 | C MINUS B UNDER THE ANOMALY REPRESENTATION")

deltas = []
for crop in (PRIMARY, CONTROL):
    for rep in REPS:
        for mname in ("gbm", "ridge"):
            for design in DESIGNS:
                k_lo = (crop, rep, mname, design, "B_demand")
                k_hi = (crop, rep, mname, design, "C_soil")
                if k_lo not in preds or k_hi not in preds:
                    continue
                y, p_lo, d = preds[k_lo]
                _, p_hi, _ = preds[k_hi]
                obs = r2_score(y, p_hi) - r2_score(y, p_lo)
                bs = boot_delta(y, p_lo, p_hi, d)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                deltas.append({"crop": crop, "rep": rep, "model": mname,
                               "design": design, "delta_r2": obs,
                               "ci_lo": lo, "ci_hi": hi,
                               "significant": "yes" if (lo > 0 or hi < 0) else "no"})
dl = pd.DataFrame(deltas)
dl.to_csv(DIR_TAB / "T13b_delta_soilwater.csv", index=False)

for rep in REPS:
    print(f"\n{rep} representation, NESTED design:")
    s = dl[(dl.rep == rep) & (dl.design == "NESTED")]
    for _, r in s.iterrows():
        print(f"  {r.crop:9s} {r.model:5s}  dR2 = {r.delta_r2:+.4f}  "
              f"95% CI [{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  sig: {r.significant}")

# ============================================================= 7. FIGURE =====
banner("STEP 7 | FIGURE")

fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=True)
order = ["A_climate", "B_demand", "C_soil", "D_stress"]
for i, crop in enumerate((PRIMARY, CONTROL)):
    for j, rep in enumerate(REPS):
        ax = axes[i, j]
        s = res[(res.crop == crop) & (res.rep == rep) & (res.model == "gbm")]
        for design in DESIGNS:
            v = s[s.design == design].set_index("block").reindex(order)
            ax.plot(range(len(order)), v.r2, "o-", label=design)
        ax.axhline(0, color="k", lw=.8)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([b.split("_")[1] for b in order], fontsize=8)
        ax.set_title(f"{crop} - {rep} predictors", fontsize=9)
        if j == 0:
            ax.set_ylabel("R2")
        if i == 0 and j == 0:
            ax.legend(fontsize=7)
fig.suptitle("F13  Absolute climate versus within-district climate anomalies",
             fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F13_representation.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F13_representation.png'}")

banner("SCRIPT 13 COMPLETE")
print("Done.")
