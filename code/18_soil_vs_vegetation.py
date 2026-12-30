"""
================================================================================
SCRIPT 18 - THE HARD TEST: SOIL WATER AGAINST A VEGETATION BASELINE
Project : Conditional value of satellite soil moisture for crop yield prediction

THE TEST THIS RUN MAKES
Script 17 showed that within-district anomalies of pre-sowing root-zone soil
water correlate with chickpea yield anomaly at r = +0.253, ahead of the best
vegetation index at +0.225, and ahead of seasonal rainfall at +0.108. For
irrigated wheat the ranking reverses. That is single-variable evidence. This
script asks whether it survives as INCREMENTAL skill in a fitted model.

A vegetation index is the crop's own observed condition: it has already
absorbed whatever water stress the plant experienced. Asking soil water to add
skill on top of it is a far harder test than adding it on top of rainfall, and
a far stronger claim if it passes.

BOTH ORDERINGS ARE RUN, DELIBERATELY
Ablation in one order confounds a block's unique contribution with whatever it
shares with blocks already present. So each block is added both before and
after the other:

  forward   climate + demand -> + vegetation -> + soil water
  reverse   climate + demand -> + soil water -> + vegetation

The forward D minus C is soil water's contribution once vegetation is known.
The reverse C minus B is its contribution when vegetation is not. The gap
between them measures how much of soil water's information the vegetation
index already carries, which is the redundancy question that
matters most.

A NULL RESULT HERE IS STILL A RESULT
If vegetation absorbs the soil-water signal entirely, that is an operationally
important finding: it means an agency already computing vegetation indices
gains nothing further from a soil-moisture product. It would be reported as
such, not buried.

PARSIMONY
Script 14 showed that skill under nested validation improves as the predictor
set shrinks. The blocks here are small and fixed in advance from crop
physiology, never chosen by their performance.

Input   : data/processed/analysis_dataset_vi.csv
Outputs : outputs/tables/T18_*.csv, outputs/figures/F18_*.png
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
F_IN = ROOT / "data" / "processed" / "analysis_dataset_vi.csv"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_FIG = ROOT / "outputs" / "figures"
for d in (DIR_TAB, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

TARGET = "anom_rel_spl"
PRIMARY, CONTROL = "CHICKPEA", "WHEAT"
SEED = 42
N_BOOT = 600
N_SBLOCK, N_TBLOCK = 5, 4          # fewer temporal blocks: only 20 seasons
MIN_TEST = 20
DESIGNS = ["RANDOM", "LOYO", "NESTED"]

# Blocks fixed in advance from crop physiology.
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
banner("STEP 1 | LOAD THE ENHANCED SAMPLE")
if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 17 first.")

df = pd.read_csv(F_IN)
need = CLIM + DEMAND + VEG + SOIL + [TARGET]
missing = [c for c in need if c not in df.columns]
if missing:
    raise SystemExit(f"Columns absent from the dataset: {missing}")

df = df.dropna(subset=need).reset_index(drop=True)
print(f"rows with every block present : {len(df)}")
print(f"seasons {df.year.min()} to {df.year.max()}   districts "
      f"{df.district_id.nunique()}   states {df.state.nunique()}")
print(f"  {PRIMARY:9s}: {int((df.crop == PRIMARY).sum())}")
print(f"  {CONTROL:9s}: {int((df.crop == CONTROL).sum())}")

# within-district anomalies, computed per crop so the two are independent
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
print(f"\nblocks: {N_SBLOCK} spatial x {N_TBLOCK} temporal "
      f"{[f'{g.min()}-{g.max()}' for g in edges]}")

Z = lambda lst: [f"z_{c}" for c in lst]
BLOCKS = {
    "A_clim": Z(CLIM),
    "B_demand": Z(CLIM + DEMAND),
    "C_fwd_veg": Z(CLIM + DEMAND + VEG),
    "D_fwd_soil": Z(CLIM + DEMAND + VEG + SOIL),
    "C_rev_soil": Z(CLIM + DEMAND + SOIL),
    "D_rev_veg": Z(CLIM + DEMAND + SOIL + VEG),
}
print("\nblocks (both orderings):")
for k, v in BLOCKS.items():
    print(f"  {k:12s} {len(v):2d} features")

# =========================================================== 2. EXPERIMENT ====
banner("STEP 2 | SKILL FOR EVERY BLOCK")

rows, preds = [], {}
t0 = time.time()
for crop in (PRIMARY, CONTROL):
    sub = df[df.crop == crop].reset_index(drop=True)
    print(f"\n{crop}  (n={len(sub)})")
    for mname, mfn in {"gbm": gbm, "ridge": ridge}.items():
        for design in DESIGNS:
            line = []
            for bname, feats in BLOCKS.items():
                res = run_cv(sub, feats, design, mfn)
                if res is None:
                    continue
                y, p, d = res
                rows.append({"crop": crop, "model": mname, "design": design,
                             "block": bname, "r2": r2_score(y, p)})
                preds[(crop, mname, design, bname)] = (y, p, d)
                line.append(f"{bname}={r2_score(y, p):+.3f}")
            print(f"  {mname:5s} {design:7s} " + " ".join(line) +
                  f"  [{time.time() - t0:5.0f}s]")

res = pd.DataFrame(rows)
res.to_csv(DIR_TAB / "T18a_block_skill.csv", index=False)

# ============================================================ 3. CONTRASTS ====
banner("STEP 3 | THE FOUR CONTRASTS THAT MATTER")
print("  soil_after_veg  D_fwd_soil - C_fwd_veg   the hard test")
print("  soil_before_veg C_rev_soil - B_demand    soil without vegetation")
print("  veg_after_soil  D_rev_veg  - C_rev_soil  vegetation's unique share")
print("  veg_before_soil C_fwd_veg  - B_demand    vegetation without soil\n")

CONTRASTS = {
    "soil_after_veg": ("C_fwd_veg", "D_fwd_soil"),
    "soil_before_veg": ("B_demand", "C_rev_soil"),
    "veg_after_soil": ("C_rev_soil", "D_rev_veg"),
    "veg_before_soil": ("B_demand", "C_fwd_veg"),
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
                            "contrast": cname, "delta_r2": obs,
                            "ci_lo": lo, "ci_hi": hi,
                            "significant": "yes" if (lo > 0 or hi < 0) else "no"})
dl = pd.DataFrame(out)
dl.to_csv(DIR_TAB / "T18b_contrasts.csv", index=False)

for design in ["NESTED", "LOYO"]:
    print(f"--- {design} ---")
    for crop in (PRIMARY, CONTROL):
        for mname in ("gbm", "ridge"):
            s = dl[(dl.crop == crop) & (dl.model == mname) & (dl.design == design)]
            if s.empty:
                continue
            print(f"  {crop:9s} {mname:5s}")
            for _, r in s.iterrows():
                print(f"    {r.contrast:16s} dR2 = {r.delta_r2:+.4f}  "
                      f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  sig: {r.significant}")
    print()

# =========================================================== 4. REDUNDANCY ====
banner("STEP 4 | HOW MUCH DOES VEGETATION ALREADY CONTAIN?")
print("redundancy = 1 - (soil after vegetation) / (soil before vegetation)")
print("1.0 means vegetation carries all of it; 0.0 means none of it.\n")

red = []
for crop in (PRIMARY, CONTROL):
    for mname in ("gbm", "ridge"):
        for design in DESIGNS:
            a = dl[(dl.crop == crop) & (dl.model == mname) &
                   (dl.design == design) & (dl.contrast == "soil_before_veg")]
            b = dl[(dl.crop == crop) & (dl.model == mname) &
                   (dl.design == design) & (dl.contrast == "soil_after_veg")]
            if a.empty or b.empty:
                continue
            before, after = float(a.delta_r2.iloc[0]), float(b.delta_r2.iloc[0])
            r = 1 - after / before if abs(before) > 1e-6 else np.nan
            red.append({"crop": crop, "model": mname, "design": design,
                        "soil_before_veg": before, "soil_after_veg": after,
                        "redundancy": r})
            if design == "NESTED":
                print(f"  {crop:9s} {mname:5s}  before {before:+.4f}  "
                      f"after {after:+.4f}  redundancy {r:+.2f}")
pd.DataFrame(red).to_csv(DIR_TAB / "T18c_redundancy.csv", index=False)

# =============================================================== 5. H2b =======
banner("STEP 5 | CHICKPEA AGAINST WHEAT   [H2b]")
for design in ["NESTED", "LOYO"]:
    for mname in ("gbm", "ridge"):
        a = dl[(dl.crop == PRIMARY) & (dl.model == mname) &
               (dl.design == design) & (dl.contrast == "soil_after_veg")]
        b = dl[(dl.crop == CONTROL) & (dl.model == mname) &
               (dl.design == design) & (dl.contrast == "soil_after_veg")]
        if a.empty or b.empty:
            continue
        da, db = float(a.delta_r2.iloc[0]), float(b.delta_r2.iloc[0])
        print(f"  {design:7s} {mname:5s}  soil beyond vegetation:  "
              f"{PRIMARY} {da:+.4f}   {CONTROL} {db:+.4f}   diff {da - db:+.4f}")
print("\nStill descriptive. The formal H2a remains the continuous test against")
print("irrigation fraction, which needs the irrigation data.")

# ============================================================= 6. FIGURE ======
banner("STEP 6 | FIGURE")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
for ax, crop in zip(axes, (PRIMARY, CONTROL)):
    s = dl[(dl.crop == crop) & (dl.model == "gbm") & (dl.design == "NESTED")]
    s = s.set_index("contrast").reindex(list(CONTRASTS))
    ax.barh(range(len(s)), s.delta_r2,
            xerr=[s.delta_r2 - s.ci_lo, s.ci_hi - s.delta_r2],
            capsize=3, color=["#2166ac", "#67a9cf", "#d6604d", "#f4a582"])
    ax.axvline(0, color="k", lw=.8)
    ax.set_yticks(range(len(s)))
    ax.set_yticklabels(s.index, fontsize=8)
    ax.set_xlabel("delta R2 (nested validation)")
    ax.set_title(crop, fontsize=10)
fig.suptitle("F18  Incremental skill of soil water and vegetation, both orderings",
             fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F18_contrasts.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F18_contrasts.png'}")

banner("SCRIPT 18 COMPLETE")
print("Done.")
