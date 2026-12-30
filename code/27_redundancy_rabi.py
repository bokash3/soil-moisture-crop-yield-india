"""
================================================================================
SCRIPT 27 - REDUNDANCY, RECOMPUTED ON THE RABI BASELINE
Project : Conditional value of soil water for crop yield anomaly prediction

WHY THIS IS NOT OPTIONAL
The redundancy ratio is what carries the mechanism in the Discussion. The
argument runs: for irrigated wheat the canopy is a sufficient statistic for
soil water, while for stored-moisture chickpea it is not, and the ratio of the
soil-water contribution after the canopy to its contribution before the canopy
is the quantitative form of that claim.

Those ratios - 0.21 to 0.40 for chickpea against 0.84 to 1.36 for wheat - were
computed against the diluted cropland mask. Every other number in the
manuscript has since moved to the rabi-specific mask. Leaving one load-bearing
statistic on a superseded baseline is exactly the kind of inconsistency a
careful referee finds, and it would undermine a section that is otherwise
among the strongest in the paper.

WHAT IS COMPUTED
The full four-block design in both orderings, on the rabi baseline:

    base                climate + atmospheric demand
    base + soil         soil water without the canopy
    base + veg          the canopy without soil water
    base + veg + soil   both

    soil_before_veg = (base + soil) - base
    soil_after_veg  = (base + veg + soil) - (base + veg)
    veg_before_soil = (base + veg) - base
    veg_after_soil  = (base + veg + soil) - (base + soil)

    redundancy = 1 - soil_after_veg / soil_before_veg

A redundancy of 1 means the canopy already carries everything soil water would
contribute; 0 means it carries none of it. Values above 1 arise when adding
soil water after the canopy actively hurts, which is informative rather than
anomalous.

Input   : data/processed/analysis_dataset_rabi.csv
Outputs : outputs/tables/T27_*.csv, outputs/figures/F27_*.png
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


def run_cv(sub, feats, design, model_fn):
    X, y = sub[feats].to_numpy(float), sub[TARGET].to_numpy(float)
    d = sub["district_id"].to_numpy()
    yt, yp, dd = [], [], []
    for tr, te in make_splits(sub, design):
        if te.sum() < MIN_TEST or tr.sum() < 150:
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
    r = np.random.default_rng(seed)
    uniq = np.unique(dists)
    by = {u: np.where(dists == u)[0] for u in uniq}
    out = np.empty(n)
    for b in range(n):
        take = r.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([by[u] for u in take])
        out[b] = r2_score(y[idx], p_hi[idx]) - r2_score(y[idx], p_lo[idx])
    return out


def boot_redundancy(y, p_base, p_soil, p_veg, p_both, dists, n=N_BOOT, seed=SEED):
    """Bootstrap the redundancy ratio itself, resampling districts.

    The ratio is a function of two differences, so propagating uncertainty
    through it directly is more honest than quoting a point estimate beside
    two separate intervals.
    """
    r = np.random.default_rng(seed)
    uniq = np.unique(dists)
    by = {u: np.where(dists == u)[0] for u in uniq}
    out = []
    for b in range(n):
        take = r.choice(uniq, size=len(uniq), replace=True)
        i = np.concatenate([by[u] for u in take])
        before = r2_score(y[i], p_soil[i]) - r2_score(y[i], p_base[i])
        after = r2_score(y[i], p_both[i]) - r2_score(y[i], p_veg[i])
        if abs(before) > 1e-4:
            out.append(1 - after / before)
    return np.array(out)


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")
if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 25 first.")

df = pd.read_csv(F_IN)
need = CLIM + DEMAND + VEG + SOIL + [TARGET]
missing = [c for c in need if c not in df.columns]
if missing:
    raise SystemExit(f"Columns absent: {missing}")
df = df.dropna(subset=need).reset_index(drop=True)
print(f"rows {len(df)}   districts {df.district_id.nunique()}   "
      f"seasons {df.year.min()}-{df.year.max()}")

if not any(c.startswith("z_") for c in df.columns):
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
BLOCKS = {
    "base": Z(CLIM + DEMAND),
    "base_soil": Z(CLIM + DEMAND + SOIL),
    "base_veg": Z(CLIM + DEMAND + VEG),
    "base_veg_soil": Z(CLIM + DEMAND + VEG + SOIL),
}
for k, v in BLOCKS.items():
    print(f"  {k:14s} {len(v):2d} features")

# =========================================================== 2. EXPERIMENT ====
banner("STEP 2 | SKILL FOR EVERY BLOCK")

res, preds = [], {}
t0 = time.time()
for crop in (PRIMARY, CONTROL):
    sub = df[df.crop == crop].reset_index(drop=True)
    print(f"\n{crop}  (n={len(sub)})")
    for mname, mfn in {"gbm": gbm, "ridge": ridge}.items():
        for design in DESIGNS:
            line = []
            for bname, feats in BLOCKS.items():
                r = run_cv(sub, feats, design, mfn)
                if r is None:
                    continue
                y, p, d = r
                res.append({"crop": crop, "model": mname, "design": design,
                            "block": bname, "r2": r2_score(y, p)})
                preds[(crop, mname, design, bname)] = (y, p, d)
                line.append(f"{bname}={r2_score(y, p):+.3f}")
            print(f"  {mname:5s} {design:7s} " + " ".join(line) +
                  f"  [{time.time() - t0:5.0f}s]")

R = pd.DataFrame(res)
R.to_csv(DIR_TAB / "T27a_block_skill.csv", index=False)

# =========================================================== 3. CONTRASTS =====
banner("STEP 3 | FOUR CONTRASTS, BOTH ORDERINGS")

CONTRASTS = {
    "soil_before_veg": ("base", "base_soil"),
    "soil_after_veg": ("base_veg", "base_veg_soil"),
    "veg_before_soil": ("base", "base_veg"),
    "veg_after_soil": ("base_soil", "base_veg_soil"),
}
out = []
for crop in (PRIMARY, CONTROL):
    for mname in ("gbm", "ridge"):
        for design in DESIGNS:
            for cname, (lo_b, hi_b) in CONTRASTS.items():
                k_lo, k_hi = (crop, mname, design, lo_b), (crop, mname, design, hi_b)
                if k_lo not in preds or k_hi not in preds:
                    continue
                y, p_lo, d = preds[k_lo]
                _, p_hi, _ = preds[k_hi]
                obs = r2_score(y, p_hi) - r2_score(y, p_lo)
                bs = boot_delta(y, p_lo, p_hi, d)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out.append({"crop": crop, "model": mname, "design": design,
                            "contrast": cname, "delta_r2": obs, "ci_lo": lo,
                            "ci_hi": hi,
                            "significant": "yes" if (lo > 0 or hi < 0) else "no"})
D = pd.DataFrame(out)
D.to_csv(DIR_TAB / "T27b_contrasts.csv", index=False)

for design in DESIGNS:
    print(f"--- {design} ---")
    for crop in (PRIMARY, CONTROL):
        for mname in ("gbm", "ridge"):
            s = D[(D.crop == crop) & (D.model == mname) & (D.design == design)]
            if s.empty:
                continue
            print(f"  {crop:9s} {mname:5s}")
            for _, r in s.iterrows():
                print(f"    {r.contrast:16s} dR2 = {r.delta_r2:+.4f}  "
                      f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  sig: {r.significant}")
    print()

# ========================================================== 4. REDUNDANCY =====
banner("STEP 4 | REDUNDANCY, WITH AN INTERVAL")
print("redundancy = 1 - (soil after canopy) / (soil before canopy)")
print("1 means the canopy carries all of it; 0 means none of it.\n")

red = []
for crop in (PRIMARY, CONTROL):
    for mname in ("gbm", "ridge"):
        for design in DESIGNS:
            keys = {b: (crop, mname, design, b) for b in BLOCKS}
            if not all(k in preds for k in keys.values()):
                continue
            y, p_base, d = preds[keys["base"]]
            _, p_soil, _ = preds[keys["base_soil"]]
            _, p_veg, _ = preds[keys["base_veg"]]
            _, p_both, _ = preds[keys["base_veg_soil"]]

            before = r2_score(y, p_soil) - r2_score(y, p_base)
            after = r2_score(y, p_both) - r2_score(y, p_veg)
            ratio = 1 - after / before if abs(before) > 1e-4 else np.nan
            bs = boot_redundancy(y, p_base, p_soil, p_veg, p_both, d)
            lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) > 100
                      else (np.nan, np.nan))
            print(f"  {crop:9s} {mname:5s} {design:7s}  before {before:+.4f}  "
                  f"after {after:+.4f}  redundancy {ratio:+.2f}  "
                  f"[{lo:+.2f}, {hi:+.2f}]")
            red.append({"crop": crop, "model": mname, "design": design,
                        "soil_before_veg": before, "soil_after_veg": after,
                        "redundancy": ratio, "red_ci_lo": lo, "red_ci_hi": hi})
RD = pd.DataFrame(red)
RD.to_csv(DIR_TAB / "T27c_redundancy.csv", index=False)

# ============================================================= 5. READING =====
banner("STEP 5 | READING")

print("Redundancy against the DILUTED mask, for comparison:")
print("  chickpea 0.21 (gbm) and 0.40 (ridge);  wheat 1.36 (gbm) and 0.84 (ridge)\n")
print("On the rabi baseline:")
for crop in (PRIMARY, CONTROL):
    s = RD[RD.crop == crop].redundancy.dropna()
    if len(s):
        print(f"  {crop:9s} {s.min():+.2f} to {s.max():+.2f}   mean {s.mean():+.2f}")

pc = RD[RD.crop == PRIMARY].redundancy.dropna()
wc = RD[RD.crop == CONTROL].redundancy.dropna()
print()
if len(pc) and len(wc) and pc.max() < wc.min():
    print("The separation is clean: every chickpea estimate is below every wheat")
    print("estimate. The canopy substitutes for soil water in the irrigated crop")
    print("and does not in the stored-moisture crop, and the conclusion no longer")
    print("depends on which cropland mask was used.")
elif len(pc) and len(wc) and pc.mean() < wc.mean():
    print("Chickpea redundancy is lower on average but the ranges overlap.")
    print("Report the full set rather than the means, and temper the wording in")
    print("the Discussion from a categorical statement to a difference in degree.")
else:
    print("The separation does not survive the sharper baseline. The mechanism")
    print("paragraph in the Discussion rests on this contrast and must be")
    print("rewritten around the incremental-skill result alone.")

# ============================================================= 6. FIGURE =====
banner("STEP 6 | FIGURE")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
order = ["soil_before_veg", "soil_after_veg", "veg_before_soil", "veg_after_soil"]
s = D[(D.model == "ridge") & (D.design == "NESTED")]
for ax, crop in zip(axes, (PRIMARY, CONTROL)):
    t = s[s.crop == crop].set_index("contrast").reindex(order).dropna(
        subset=["delta_r2"])
    if len(t):
        ax.barh(range(len(t)), t.delta_r2,
                xerr=[t.delta_r2 - t.ci_lo, t.ci_hi - t.delta_r2], capsize=3,
                color=["#2166ac", "#92c5de", "#b2182b", "#f4a582"])
        ax.set_yticks(range(len(t)))
        ax.set_yticklabels(t.index, fontsize=8)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("delta R2 (nested)")
    ax.set_title(crop, fontsize=10)
fig.suptitle("F27  Both orderings on the rabi-specific baseline", fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F27_redundancy_rabi.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F27_redundancy_rabi.png'}")

banner("SCRIPT 27 COMPLETE")
print("Done.")
