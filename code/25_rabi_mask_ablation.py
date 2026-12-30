"""
================================================================================
SCRIPT 25 - THE CENTRAL TEST AGAINST A SHARPENED VEGETATION BASELINE
Project : Conditional value of soil water for crop yield anomaly prediction

WHAT THE NEW MASK CHANGED
Restricting to pixels with a rabi phenological signature raised February NDVI
from 0.460 to 0.578 and March from 0.365 to 0.481, moved the seasonal peak from
January to February - the correct timing for grain filling in a rabi crop - and
widened the seasonal amplitude from 0.219 to 0.269. Mean rabi-cropped fraction
is 0.563, median 0.649.

The vegetation baseline is therefore materially stronger than the one used in
script 18, which is the comparison needed.

WHAT THIS SCRIPT DOES
Re-runs the central contrast - what soil water adds beyond climate, atmospheric
demand and canopy state - with both masks, on identical rows, folds and models.
Only the vegetation variables differ.

THIS IS A TEST THE PAPER CAN LOSE
A sharper canopy index should absorb more of the crop's water-stress response.
If the soil-water contribution survives against it, the central claim is
considerably more secure than it was. If it shrinks towards zero, the earlier
result was partly an artefact of a weak baseline, and that is the finding to
report. Both outcomes are written into the reading at the end, so neither can
be reached by choosing after the fact.

A NOTE ON SAMPLE
Fifty-four of 352 districts have less than 5% rabi-cropped pixels and return
missing vegetation values under the sharper mask. Rows are restricted to those
where BOTH masks yield a value, so the two baselines are compared on exactly
the same observations rather than on different samples.

Inputs  : data/processed/analysis_dataset_vi.csv   (diluted-mask features)
          data/processed/modis_rabi_district.csv   (rabi-mask series)
Outputs : outputs/tables/T25_*.csv, outputs/figures/F25_*.png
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
F_RABI = ROOT / "data" / "processed" / "modis_rabi_district.csv"
DIR_PROC = ROOT / "data" / "processed"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_FIG = ROOT / "outputs" / "figures"
for d in (DIR_PROC, DIR_TAB, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

TARGET = "anom_rel_spl"
PRIMARY, CONTROL = "CHICKPEA", "WHEAT"
SEED = 42
N_BOOT = 2000
N_SBLOCK, N_TBLOCK = 5, 4
MIN_TEST = 20
DESIGNS = ["LOYO", "NESTED"]
MONTHS = ["oct", "nov", "dec", "jan", "feb", "mar", "apr"]

CLIM = ["w3_repro_tmean_c", "w4_matur_heat_excess", "w2_veg_precip_mm",
        "season_precip_mm", "w3_repro_vpd_max_kpa", "season_srad_mj_day"]
DEMAND = ["season_pet_mm", "season_water_deficit_mm"]
VEG_DIL = ["evi_peak", "ndvi_integral", "ndvi_feb", "ndvi_amplitude"]
VEG_RABI = ["revi_peak", "rndvi_integral", "rndvi_feb", "rndvi_amplitude"]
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


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD AND BUILD RABI-MASK FEATURES")
for f in (F_MAIN, F_RABI):
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run scripts 17 and 24 first.")

main = pd.read_csv(F_MAIN)
rabi = pd.read_csv(F_RABI)
print(f"main {len(main)} rows   rabi-mask series {len(rabi)} rows")

feat = rabi[["district_id", "year"]].copy()
new = {}
for src, tag in (("rndvi", "rndvi"), ("revi", "revi")):
    cols = {m: f"{m}_{src}" for m in MONTHS if f"{m}_{src}" in rabi.columns}
    if len(cols) < 5:
        continue
    peak = rabi[[cols[m] for m in ("jan", "feb", "mar") if m in cols]].max(axis=1)
    trough = rabi[[cols[m] for m in ("oct", "nov") if m in cols]].min(axis=1)
    new[f"{tag}_peak"] = peak
    new[f"{tag}_amplitude"] = peak - trough
    new[f"{tag}_integral"] = rabi[[cols[m] for m in
                                   ("nov", "dec", "jan", "feb", "mar", "apr")
                                   if m in cols]].sum(axis=1)
    for m in MONTHS:
        if m in cols:
            new[f"{tag}_{m}"] = rabi[cols[m]]
if "rabi_fraction" in rabi.columns:
    new["rabi_fraction"] = rabi["rabi_fraction"]
feat = pd.concat([feat, pd.DataFrame(new, index=feat.index)], axis=1)
print(f"rabi-mask features built: {len([c for c in feat.columns if c not in ('district_id', 'year')])}")

df = main.merge(feat, on=["district_id", "year"], how="left")

need = CLIM + DEMAND + VEG_DIL + VEG_RABI + SOIL + [TARGET]
missing = [c for c in need if c not in df.columns]
if missing:
    raise SystemExit(f"Columns absent: {missing}")

before = len(df)
df = df.dropna(subset=need).reset_index(drop=True)
print(f"\nrows with BOTH masks present: {len(df)} of {before}")
print(f"districts {df.district_id.nunique()}   states {df.state.nunique()}   "
      f"seasons {df.year.min()}-{df.year.max()}")
for c in (PRIMARY, CONTROL):
    print(f"  {c:9s}: {int((df.crop == c).sum())}")
if "rabi_fraction" in df.columns:
    rf = df.drop_duplicates("district_id")["rabi_fraction"].dropna()
    print(f"rabi_fraction in this sample: {rf.min():.3f} .. {rf.max():.3f}  "
          f"mean {rf.mean():.3f}")

# ====================================================== 2. ANOMALY TRANSFORM ==
allv = CLIM + DEMAND + VEG_DIL + VEG_RABI + SOIL
work = {}
for c in allv:
    g = df.groupby(["district_id", "crop"])[c]
    sd = g.transform("std").replace(0, np.nan)
    work[f"z_{c}"] = (df[c] - g.transform("mean")) / sd
df = pd.concat([df, pd.DataFrame(work, index=df.index)], axis=1)
df[list(work)] = df[list(work)].fillna(0.0)

states = sorted(df.state.unique())
perm = rng.permutation(len(states))
years = np.sort(df.year.unique())
edges = np.array_split(years, N_TBLOCK)
df = pd.concat([df, pd.DataFrame({
    "sblock": df.state.map({s: int(perm[i] % N_SBLOCK) for i, s in enumerate(states)}),
    "tblock": df.year.map({int(y): i for i, g in enumerate(edges) for y in g}),
}, index=df.index)], axis=1)

# ============================================= 3. SINGLE-VARIABLE COMPARISON ==
banner("STEP 2 | DOES THE SHARPER INDEX CORRELATE BETTER WITH YIELD?")
print("Within-district anomalies. The diluted values are the benchmark to beat.\n")

rows = []
for crop in (PRIMARY, CONTROL):
    s = df[df.crop == crop]
    print(f"{crop}  (n={len(s)})")
    for dil, rab, lab in zip(VEG_DIL, VEG_RABI,
                             ["EVI peak", "NDVI integral", "February NDVI",
                              "NDVI amplitude"]):
        rd = pearsonr(s[f"z_{dil}"], s[TARGET])[0]
        rr = pearsonr(s[f"z_{rab}"], s[TARGET])[0]
        print(f"  {lab:16s} diluted {rd:+.3f}   rabi mask {rr:+.3f}   "
              f"change {rr - rd:+.3f}")
        rows.append({"crop": crop, "feature": lab, "r_diluted": rd,
                     "r_rabi": rr, "change": rr - rd})
    rs = pearsonr(s["z_w1_presow_sm_rootzone"], s[TARGET])[0]
    print(f"  {'(pre-sowing soil water)':16s} {rs:+.3f}   <- for comparison\n")
pd.DataFrame(rows).to_csv(DIR_TAB / "T25a_single_variable.csv", index=False)

# ============================================================== 4. BLOCKS =====
banner("STEP 3 | ABLATION WITH BOTH VEGETATION BASELINES")
Z = lambda lst: [f"z_{c}" for c in lst]
BLOCKS = {
    "base": Z(CLIM + DEMAND),
    "veg_diluted": Z(CLIM + DEMAND + VEG_DIL),
    "veg_rabi": Z(CLIM + DEMAND + VEG_RABI),
    "veg_diluted_soil": Z(CLIM + DEMAND + VEG_DIL + SOIL),
    "veg_rabi_soil": Z(CLIM + DEMAND + VEG_RABI + SOIL),
}
for k, v in BLOCKS.items():
    print(f"  {k:18s} {len(v):2d} features")
print()

res, preds = [], {}
t0 = time.time()
for crop in (PRIMARY, CONTROL):
    sub = df[df.crop == crop].reset_index(drop=True)
    print(f"{crop}  (n={len(sub)})")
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
    print()

R = pd.DataFrame(res)
R.to_csv(DIR_TAB / "T25b_block_skill.csv", index=False)

# =========================================================== 5. CONTRASTS =====
banner("STEP 4 | SOIL WATER BEYOND EACH VEGETATION BASELINE")

CONTRASTS = {
    "soil_after_diluted": ("veg_diluted", "veg_diluted_soil"),
    "soil_after_rabi": ("veg_rabi", "veg_rabi_soil"),
    "veg_diluted_gain": ("base", "veg_diluted"),
    "veg_rabi_gain": ("base", "veg_rabi"),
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
D.to_csv(DIR_TAB / "T25c_contrasts.csv", index=False)

for design in DESIGNS:
    print(f"--- {design} ---")
    for crop in (PRIMARY, CONTROL):
        for mname in ("gbm", "ridge"):
            s = D[(D.crop == crop) & (D.model == mname) & (D.design == design)]
            if s.empty:
                continue
            print(f"  {crop:9s} {mname:5s}")
            for _, r in s.iterrows():
                print(f"    {r.contrast:20s} dR2 = {r.delta_r2:+.4f}  "
                      f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  sig: {r.significant}")
    print()

# ============================================================= 6. READING =====
banner("STEP 5 | READING")

print("Did the sharper mask strengthen the vegetation baseline?")
for crop in (PRIMARY, CONTROL):
    a = D[(D.crop == crop) & (D.contrast == "veg_diluted_gain")].delta_r2.mean()
    b = D[(D.crop == crop) & (D.contrast == "veg_rabi_gain")].delta_r2.mean()
    print(f"  {crop:9s} vegetation gain: diluted {a:+.4f}  ->  rabi {b:+.4f}  "
          f"({b - a:+.4f})")

print("\nDid the soil-water contribution survive the harder baseline?")
for crop in (PRIMARY, CONTROL):
    for design in DESIGNS:
        s = D[(D.crop == crop) & (D.design == design) &
              (D.contrast == "soil_after_rabi")]
        t = D[(D.crop == crop) & (D.design == design) &
              (D.contrast == "soil_after_diluted")]
        if s.empty:
            continue
        nsig = int((s.significant == "yes").sum())
        print(f"  {crop:9s} {design:7s}  diluted {t.delta_r2.mean():+.4f}  ->  "
              f"rabi {s.delta_r2.mean():+.4f}   significant in {nsig}/{len(s)}")

key = D[(D.crop == PRIMARY) & (D.contrast == "soil_after_rabi")]
nsig = int((key.significant == "yes").sum())
pos = int((key.delta_r2 > 0).sum())
print()
if nsig >= 3 and pos == len(key):
    print("The soil-water contribution survives the sharpened baseline for the")
    print("stored-moisture crop. The central claim is now made against a canopy")
    print("index that actually follows the rabi crop, which is a materially")
    print("stronger version of the same test.")
elif pos == len(key):
    print("Positive throughout but not consistently significant. Report the")
    print("effect size against both baselines and let the reader see the")
    print("attenuation rather than reporting only the favourable one.")
else:
    print("The contribution does not survive the sharper baseline. The earlier")
    print("result was then partly an artefact of a diluted canopy index, and")
    print("the paper's framing must change accordingly: the honest statement")
    print("becomes that a well-specified canopy index captures what soil water")
    print("would otherwise contribute. Both baselines must still be reported.")

print("\nBoth masks are reported side by side in the manuscript. The difference")
print("between them is itself a result: it measures how much a vegetation")
print("baseline in this literature depends on how cropland is defined.")

# ============================================================= 7. FIGURE =====
banner("STEP 6 | FIGURE")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), sharey=True)
order = ["soil_after_diluted", "soil_after_rabi",
         "veg_diluted_gain", "veg_rabi_gain"]
for ax, crop in zip(axes, (PRIMARY, CONTROL)):
    s = (D[(D.crop == crop) & (D.model == "ridge") & (D.design == "NESTED")]
         .set_index("contrast").reindex(order).dropna(subset=["delta_r2"]))
    if len(s):
        ax.barh(range(len(s)), s.delta_r2,
                xerr=[s.delta_r2 - s.ci_lo, s.ci_hi - s.delta_r2], capsize=3,
                color=["#92c5de", "#2166ac", "#f4a582", "#b2182b"])
        ax.set_yticks(range(len(s)))
        ax.set_yticklabels(s.index, fontsize=8)
    ax.axvline(0, color="k", lw=.8)
    ax.set_xlabel("delta R2 (nested)")
    ax.set_title(crop, fontsize=10)
fig.suptitle("F25  Soil water against a diluted and a rabi-specific canopy baseline",
             fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F25_mask_comparison.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F25_mask_comparison.png'}")

out_f = DIR_PROC / "analysis_dataset_rabi.csv"
df.to_csv(out_f, index=False)
print(f"dataset -> {out_f}  ({df.shape[0]} x {df.shape[1]})")

banner("SCRIPT 25 COMPLETE")
print("Done.")
