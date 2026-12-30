"""
================================================================================
SCRIPT 21 - DOES SATELLITE OBSERVATION ADD ANYTHING TO A MODEL?
Project : Conditional value of satellite soil moisture for crop yield prediction

THE QUESTION THE WHOLE STUDY WAS BUILT FOR
ERA5-Land soil water is precipitation routed through a land surface model, with
no soil-moisture observation in it. SMAP L4 assimilates L-band brightness
temperatures from the SMAP radiometer into a land model. Holding everything
else fixed, the difference between them is the observational content.

    T1  ERA5-Land   model only
    T3  SMAP L4     model + satellite assimilation
    T3 - T1         what the satellite adds

WHY THIS IS A FAIR CONTRAST AND NOT A HORSE RACE
The two products enter in exactly the same positions: pre-sowing root-zone
water, reproductive-stage root-zone water, and seasonal drawdown. Same rows,
same folds, same baseline, same number of features. Nothing differs except the
source, so the comparison cannot be won by giving one product more room.

A DIAGNOSTIC BEFORE ANY MODEL
If the two products' anomalies correlate at 0.95 they carry the same
information and no difference should be expected. If they correlate at 0.6
there is independent content worth testing. That correlation is reported first,
because it sets what the modelling can possibly show.

WHY FIVE SEASONS ARE ENOUGH HERE AND WOULD NOT BE OTHERWISE
Nothing new is being estimated from scratch. This is a paired contrast, so the
district effects, the baseline skill and the fold structure all cancel. The
same five seasons would be far too few to establish absolute skill, and no such
claim is made from them.

ANOMALIES BY DEMEANING, NOT Z-SCORING
Elsewhere predictors are district z-scores. With only five seasons a district
standard deviation is estimated from five points and is unstable, so here the
district mean is subtracted without dividing. The same transform is applied to
both products, so the contrast stays symmetric.

Inputs  : data/processed/analysis_dataset_vi.csv
          data/processed/smap_monthly_district.csv
Outputs : outputs/tables/T21_*.csv, outputs/figures/F21_*.png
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
N_SBLOCK = 5
MIN_TEST = 15
DESIGNS = ["LOYO", "LOSO", "NESTED"]

CLIM = ["w3_repro_tmean_c", "w4_matur_heat_excess", "w2_veg_precip_mm",
        "season_precip_mm", "w3_repro_vpd_max_kpa", "season_srad_mj_day"]
DEMAND = ["season_pet_mm", "season_water_deficit_mm"]
VEG = ["evi_peak", "ndvi_integral", "ndvi_feb", "ndvi_amplitude"]
ERA_SOIL = ["w1_presow_sm_rootzone", "w3_repro_sm_rootzone", "sm_depletion"]


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


def gbm():
    return HistGradientBoostingRegressor(
        max_depth=3, max_iter=250, learning_rate=0.05, min_samples_leaf=20,
        l2_regularization=2.0, early_stopping=False, random_state=SEED)


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def make_splits(sub, design):
    if design == "LOYO":
        return [((sub.year != y).to_numpy(), (sub.year == y).to_numpy())
                for y in np.sort(sub.year.unique())]
    if design == "LOSO":
        return [((sub.state != s).to_numpy(), (sub.state == s).to_numpy())
                for s in sorted(sub.state.unique())]
    return [(((sub.sblock != a) & (sub.year != y)).to_numpy(),
             ((sub.sblock == a) & (sub.year == y)).to_numpy())
            for a in range(N_SBLOCK) for y in np.sort(sub.year.unique())]


def run_cv(sub, feats, design, model_fn):
    X, y = sub[feats].to_numpy(float), sub[TARGET].to_numpy(float)
    d = sub["district_id"].to_numpy()
    yt, yp, dd = [], [], []
    for tr, te in make_splits(sub, design):
        if te.sum() < MIN_TEST or tr.sum() < 100:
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
banner("STEP 1 | LOAD AND ALIGN THE TWO PRODUCTS")
for f in (F_MAIN, F_SMAP):
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run scripts 17 and 20 first.")

main = pd.read_csv(F_MAIN)
smap = pd.read_csv(F_SMAP)
print(f"main dataset : {len(main)} rows, seasons {main.year.min()}-{main.year.max()}")
print(f"SMAP         : {len(smap)} rows, seasons {smap.year.min()}-{smap.year.max()}")

# Build SMAP variables in exactly the same positions as the ERA5-Land ones.
sm = smap[["district_id", "year"]].copy()
built = {}
for kind in ("sm_rootzone", "sm_rootzone_wetness"):
    pre = [f"{m}_smap_{kind}" for m in ("sep", "oct") if f"{m}_smap_{kind}" in smap]
    rep = [f"{m}_smap_{kind}" for m in ("jan", "feb") if f"{m}_smap_{kind}" in smap]
    mat = [f"{m}_smap_{kind}" for m in ("mar", "apr") if f"{m}_smap_{kind}" in smap]
    if not (pre and rep and mat):
        continue
    tag = "rz" if kind == "sm_rootzone" else "rzw"
    built[f"smap_presow_{tag}"] = smap[pre].mean(axis=1)
    built[f"smap_repro_{tag}"] = smap[rep].mean(axis=1)
    built[f"smap_depletion_{tag}"] = smap[pre].mean(axis=1) - smap[mat].mean(axis=1)
sm = pd.concat([sm, pd.DataFrame(built, index=sm.index)], axis=1)

SMAP_SOIL = ["smap_presow_rz", "smap_repro_rz", "smap_depletion_rz"]
SMAP_ALT = ["smap_presow_rzw", "smap_repro_rzw", "smap_depletion_rzw"]
print(f"SMAP features built: {list(built)}")

df = main.merge(sm, on=["district_id", "year"], how="inner")
need = CLIM + DEMAND + VEG + ERA_SOIL + SMAP_SOIL + [TARGET]
df = df.dropna(subset=[c for c in need if c in df.columns]).reset_index(drop=True)

print(f"\npaired sample (both products present): {len(df)} rows")
print(f"seasons {df.year.min()}-{df.year.max()}   districts {df.district_id.nunique()}"
      f"   states {df.state.nunique()}")
for c in (PRIMARY, CONTROL):
    print(f"  {c:9s}: {int((df.crop == c).sum())}")

# ================================================== 2. PRE-MODEL DIAGNOSTIC ===
banner("STEP 2 | HOW DIFFERENT ARE THE TWO PRODUCTS?")
print("District-demeaned anomalies. A correlation near 1 would mean the")
print("satellite adds nothing new and no model could show otherwise.\n")

ALLVARS = CLIM + DEMAND + VEG + ERA_SOIL + SMAP_SOIL + SMAP_ALT
ALLVARS = [c for c in ALLVARS if c in df.columns]
anom = {}
for c in ALLVARS:
    g = df.groupby(["district_id", "crop"])[c]
    anom[f"a_{c}"] = df[c] - g.transform("mean")
df = pd.concat([df, pd.DataFrame(anom, index=df.index)], axis=1)
df[list(anom)] = df[list(anom)].fillna(0.0)

pairs = [("w1_presow_sm_rootzone", "smap_presow_rz", "pre-sowing root zone"),
         ("w3_repro_sm_rootzone", "smap_repro_rz", "reproductive root zone"),
         ("sm_depletion", "smap_depletion_rz", "seasonal drawdown")]
diag = []
for a, b, lab in pairs:
    if f"a_{a}" in df and f"a_{b}" in df:
        d = df[[f"a_{a}", f"a_{b}"]].dropna()
        r, p = pearsonr(d.iloc[:, 0], d.iloc[:, 1])
        print(f"  {lab:24s} r(ERA5-Land, SMAP) = {r:+.3f}   (n={len(d)})")
        diag.append({"variable": lab, "r": r, "p": p, "n": len(d)})
pd.DataFrame(diag).to_csv(DIR_TAB / "T21a_product_agreement.csv", index=False)

rbar = np.mean([d["r"] for d in diag]) if diag else np.nan
print(f"\nmean agreement: {rbar:+.3f}")
if rbar > 0.9:
    print("  -> Nearly interchangeable. Expect little or no difference in skill;")
    print("     that itself is the finding, and it is a strong one.")
elif rbar > 0.6:
    print("  -> Substantial shared signal with real independent content. This is")
    print("     the interesting case: the modelling can discriminate.")
else:
    print("  -> Largely independent. Check depth definitions and units before")
    print("     interpreting any skill difference as observational content.")

# ============================================================ 3. BLOCKS ======
banner("STEP 3 | FEATURE BLOCKS")
A = lambda lst: [f"a_{c}" for c in lst if f"a_{c}" in df.columns]
BASE = A(CLIM + DEMAND + VEG)
BLOCKS = {
    "base": BASE,
    "base_T1_era5": BASE + A(ERA_SOIL),
    "base_T3_smap": BASE + A(SMAP_SOIL),
    "base_T3_smapw": BASE + A(SMAP_ALT),
    "base_T1_T3": BASE + A(ERA_SOIL) + A(SMAP_SOIL),
}
for k, v in BLOCKS.items():
    print(f"  {k:14s} {len(v):2d} features")

rng0 = np.random.default_rng(SEED)
states = sorted(df.state.unique())
perm = rng0.permutation(len(states))
df = pd.concat([df, pd.DataFrame(
    {"sblock": df.state.map({s: int(perm[i] % N_SBLOCK)
                             for i, s in enumerate(states)})}, index=df.index)],
    axis=1)

# ========================================================== 4. EXPERIMENT ====
banner("STEP 4 | SKILL FOR EVERY BLOCK")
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
                             "block": bname, "r2": r2_score(y, p), "n": len(y)})
                preds[(crop, mname, design, bname)] = (y, p, d)
                line.append(f"{bname.replace('base_', '')}={r2_score(y, p):+.3f}")
            print(f"  {mname:5s} {design:7s} " + " ".join(line) +
                  f"  [{time.time() - t0:5.0f}s]")

res = pd.DataFrame(rows)
res.to_csv(DIR_TAB / "T21b_block_skill.csv", index=False)

# ========================================================== 5. CONTRASTS =====
banner("STEP 5 | THE CONTRASTS")
print("  T1_gain    base_T1_era5 - base        modelled soil water")
print("  T3_gain    base_T3_smap - base        satellite soil moisture")
print("  T3_over_T1 base_T1_T3   - base_T1_era5   satellite ON TOP of model  <-")
print("  T1_over_T3 base_T1_T3   - base_T3_smap   model on top of satellite\n")

CONTRASTS = {
    "T1_gain": ("base", "base_T1_era5"),
    "T3_gain": ("base", "base_T3_smap"),
    "T3_wetness_gain": ("base", "base_T3_smapw"),
    "T3_over_T1": ("base_T1_era5", "base_T1_T3"),
    "T1_over_T3": ("base_T3_smap", "base_T1_T3"),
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
dl = pd.DataFrame(out)
dl.to_csv(DIR_TAB / "T21c_contrasts.csv", index=False)

for design in DESIGNS:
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

# ============================================================= 6. READING ====
banner("STEP 6 | READING")
key = dl[(dl.contrast == "T3_over_T1") & (dl.crop == PRIMARY)]
n_sig = int((key.significant == "yes").sum())
pos = int((key.delta_r2 > 0).sum())
print(f"For {PRIMARY}, satellite ON TOP of the model product:")
print(f"  positive in {pos} of {len(key)} specifications, "
      f"significant in {n_sig}")
if n_sig >= len(key) - 1 and pos == len(key):
    print("  -> The satellite carries information the land model does not. The")
    print("     paper's central claim about SATELLITE soil moisture is earned,")
    print("     not assumed from a model product.")
elif pos >= len(key) - 1:
    print("  -> Consistently positive but not always significant on five")
    print("     seasons. Report the effect size with its interval and say")
    print("     plainly that the SMAP record limits the power.")
else:
    print("  -> No detectable observational content beyond the land model at")
    print("     this scale. That is a substantive result: at district scale and")
    print("     monthly resolution, assimilating L-band observations does not")
    print("     change what can be predicted about yield. It must be reported,")
    print("     and it would reframe the title rather than sink the paper.")

print("\nSample-size caveat, to be repeated in the paper: five rabi seasons.")
print("This contrast is paired, which is why it is informative at all, but no")
print("absolute skill claim is made from this window.")

# ============================================================= 7. FIGURE =====
banner("STEP 7 | FIGURE")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
order = ["T1_gain", "T3_gain", "T3_over_T1", "T1_over_T3"]
for ax, crop in zip(axes, (PRIMARY, CONTROL)):
    s = dl[(dl.crop == crop) & (dl.model == "ridge") & (dl.design == "LOYO")]
    s = s.set_index("contrast").reindex(order).dropna(subset=["delta_r2"])
    if len(s):
        ax.barh(range(len(s)), s.delta_r2,
                xerr=[s.delta_r2 - s.ci_lo, s.ci_hi - s.delta_r2],
                capsize=3, color=["#4393c3", "#2166ac", "#b2182b", "#f4a582"])
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(s.index, fontsize=8)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("delta R2")
    ax.set_title(crop, fontsize=10)
fig.suptitle("F21  Modelled versus satellite soil moisture, 2015-2019", fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F21_smap_vs_era5.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F21_smap_vs_era5.png'}")

banner("SCRIPT 21 COMPLETE")
print("Done.")
