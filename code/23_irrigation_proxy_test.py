"""
================================================================================
SCRIPT 23 - TESTING THE MODEL-BLINDNESS EXPLANATION       [H6]
Project : Conditional value of satellite soil moisture for crop yield prediction

THE RESULT THAT NEEDS EXPLAINING
Script 22 found the opposite of what the design anticipated. The unique
information contributed by SMAP, beyond ERA5-Land, was:

    chickpea (stored moisture)  0.013, against 0.063 unique to ERA5-Land
    wheat    (irrigated)        0.056, against 0.019 unique to ERA5-Land

A clean reversal, consistent across both SMAP forms, all terms significant.
The satellite mattered more for the IRRIGATED crop.

THE PROPOSED MECHANISM
ERA5-Land has no irrigation in it. Its soil water is precipitation routed
through a land surface model, and no rainfall forcing contains water a farmer
pumped from a well. SMAP L4 assimilates observed L-band brightness temperature,
so it senses water in the ground whatever its source.

So the satellite should add most where the land model is blind - under
irrigation - rather than where the crop is most water-limited. That would make
the finding physically coherent rather than anomalous.

HOW IT IS TESTED WITHOUT THE IRRIGATION DATA
If irrigation is what SMAP sees and ERA5-Land misses, the divergence between
the two products should itself be an irrigation signal. It is built as a
difference of differences:

    proxy(d) = mean[SMAP - ERA5](Jan-Feb)  -  mean[SMAP - ERA5](Sep-Oct)

Jan-Feb is the dry peak of the irrigation season; Sep-Oct is right after the
monsoon, when both products are wet for the same reason. Differencing the two
removes any constant offset between the products in that district, leaving
water present in the irrigation season that a rainfall-driven model cannot
account for.

THE TEST
Whether the unique contribution of SMAP grows with that proxy, as an
interaction. A positive interaction supports the mechanism; a null rejects it
and sends the explanation back for rebuilding.

WHAT THIS IS NOT
A proxy built from the two products being compared is circular if used to claim
irrigation fractions. It is used only to ORDER districts, and the claim rests
on the interaction with YIELD - a third variable neither product contains.
The direct test still requires district irrigation statistics.

Inputs  : data/processed/analysis_dataset_vi.csv
          data/processed/smap_monthly_district.csv
Outputs : outputs/tables/T23_*.csv, outputs/figures/F23_*.png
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
CONTROLS = ["season_precip_mm", "w3_repro_tmean_c", "evi_peak"]

rng = np.random.default_rng(SEED)


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


def r2_of(X, y):
    return 0.0 if X.shape[1] == 0 else r2_score(y, LinearRegression().fit(X, y).predict(X))


def commonality(y, Xa, Xb):
    both = np.hstack([Xa, Xb])
    rb, ra, rbb = r2_of(both, y), r2_of(Xa, y), r2_of(Xb, y)
    ua, ub = rb - rbb, rb - ra
    return {"r2_both": rb, "unique_a": ua, "unique_b": ub,
            "shared": rb - ua - ub}


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")
for f in (F_MAIN, F_SMAP):
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run scripts 17 and 20 first.")

main = pd.read_csv(F_MAIN)
smap = pd.read_csv(F_SMAP)

sm = smap[["district_id", "year"]].copy()
built = {}
pre = [f"{m}_smap_sm_rootzone" for m in ("sep", "oct")]
rep = [f"{m}_smap_sm_rootzone" for m in ("jan", "feb")]
mat = [f"{m}_smap_sm_rootzone" for m in ("mar", "apr")]
built["smap_presow_rz"] = smap[pre].mean(axis=1)
built["smap_repro_rz"] = smap[rep].mean(axis=1)
built["smap_depletion_rz"] = smap[pre].mean(axis=1) - smap[mat].mean(axis=1)
sm = pd.concat([sm, pd.DataFrame(built, index=sm.index)], axis=1)

df = main.merge(sm, on=["district_id", "year"], how="inner")
allv = [c for c in ERA_SOIL + SMAP_SOIL + CONTROLS if c in df.columns]
df = df.dropna(subset=allv + [TARGET]).reset_index(drop=True)
print(f"rows {len(df)}   seasons {df.year.min()}-{df.year.max()}   "
      f"districts {df.district_id.nunique()}")

# ======================================================= 2. BUILD PROXY =======
banner("STEP 2 | BUILD THE IRRIGATION PROXY")
print("proxy = [SMAP - ERA5] in Jan-Feb  minus  [SMAP - ERA5] in Sep-Oct\n")

d1 = df["smap_repro_rz"] - df["w3_repro_sm_rootzone"]
d0 = df["smap_presow_rz"] - df["w1_presow_sm_rootzone"]
df = pd.concat([df, pd.DataFrame({"divergence": d1 - d0}, index=df.index)], axis=1)

proxy = df.groupby("district_id")["divergence"].mean().rename("proxy")
print(f"district proxy: {proxy.min():+.4f} .. {proxy.max():+.4f}   "
      f"mean {proxy.mean():+.4f}   sd {proxy.std():.4f}")
print("A higher value means the satellite sees water in the dry season that a")
print("rainfall-driven land model does not account for.")

df = df.merge(proxy, on="district_id", how="left")

# ==================================================== 3. VALIDATE PROXY =======
banner("STEP 3 | DOES THE PROXY BEHAVE LIKE IRRIGATION?")
print("Three independent checks. None proves it; together they either support")
print("the interpretation or undermine it.\n")

dd = df.drop_duplicates("district_id").set_index("district_id")
area = (df.pivot_table(index="district_id", columns="crop",
                       values="area_1000ha", aggfunc="mean"))
checks = []
if {PRIMARY, CONTROL}.issubset(area.columns):
    share = (area[CONTROL] / (area[CONTROL] + area[PRIMARY])).rename("wheat_share")
    d = pd.concat([proxy, share], axis=1).dropna()
    r, p = pearsonr(d.proxy, d.wheat_share)
    print(f"  wheat area share      r = {r:+.3f}  p = {p:.1e}   (n={len(d)})")
    print("    wheat is the irrigated crop, so a positive r supports the proxy")
    checks.append(("wheat_area_share", r, p, len(d)))

for col, lab, expect in [("season_precip_mm", "seasonal rainfall", "negative"),
                         ("w3_repro_tmean_c", "reproductive temperature", "either")]:
    if col in dd.columns:
        d = pd.concat([proxy, dd[col]], axis=1).dropna()
        r, p = pearsonr(d.proxy, d[col])
        print(f"  {lab:21s} r = {r:+.3f}  p = {p:.1e}   (expect {expect})")
        checks.append((lab, r, p, len(d)))
print("\n  Irrigation is concentrated where rainfall is insufficient, so a")
print("  negative correlation with rainfall is the expected direction.")
pd.DataFrame(checks, columns=["check", "r", "p", "n"]).to_csv(
    DIR_TAB / "T23a_proxy_validation.csv", index=False)

# ================================================ 4. THE INTERACTION TEST =====
banner("STEP 4 | DOES SMAP MATTER MORE WHERE THE PROXY IS HIGH?   [H6]")
print("Composite indices are used so the interaction has one coefficient")
print("rather than three, which keeps the test readable and its power intact.\n")

work = {}
for c in allv + [TARGET]:
    g = df.groupby(["district_id", "crop"])[c]
    work[f"d_{c}"] = df[c] - g.transform("mean")
df = pd.concat([df, pd.DataFrame(work, index=df.index)], axis=1)

rows = []
for crop in (PRIMARY, CONTROL):
    s = df[df.crop == crop].reset_index(drop=True)
    y = s[f"d_{TARGET}"].to_numpy(float)

    def idx(cols):
        M = s[[f"d_{c}" for c in cols]].to_numpy(float)
        M = (M - M.mean(0)) / M.std(0)
        return M.mean(1)

    era, sat = idx(ERA_SOIL), idx(SMAP_SOIL)
    pr = s["proxy"].to_numpy(float)
    pr = (pr - pr.mean()) / pr.std()
    Zc = s[[f"d_{c}" for c in CONTROLS]].to_numpy(float)

    # The proxy is constant within a district, and the target has had its
    # district mean removed, so a proxy main effect is not identifiable here
    # and would always come back as zero. Only its interactions carry
    # information: they ask whether the SLOPE on each product changes with it.
    X = np.column_stack([era, sat, era * pr, sat * pr, Zc])
    names = ["era5_index", "smap_index", "era5_x_proxy", "smap_x_proxy"] + CONTROLS
    fit = LinearRegression().fit(X, y)

    uniq = s.district_id.unique()
    by = {u: np.where(s.district_id.to_numpy() == u)[0] for u in uniq}
    boots = np.empty((N_BOOT, X.shape[1]))
    for b in range(N_BOOT):
        take = rng.choice(uniq, size=len(uniq), replace=True)
        i = np.concatenate([by[u] for u in take])
        boots[b] = LinearRegression().fit(X[i], y[i]).coef_

    print(f"{crop}  (n={len(s)})   model R2 = {r2_score(y, fit.predict(X)):.4f}")
    for j, nm in enumerate(names):
        lo, hi = np.percentile(boots[:, j], [2.5, 97.5])
        sig = "yes" if (lo > 0 or hi < 0) else "no"
        mark = "  <--" if nm == "smap_x_proxy" else ""
        print(f"  {nm:16s} beta = {fit.coef_[j]:+.4f}  "
              f"[{lo:+.4f}, {hi:+.4f}]  sig: {sig}{mark}")
        rows.append({"crop": crop, "term": nm, "beta": fit.coef_[j],
                     "ci_lo": lo, "ci_hi": hi, "significant": sig})
    print()
R = pd.DataFrame(rows)
R.to_csv(DIR_TAB / "T23b_interaction.csv", index=False)

# ================================================= 5. TERCILE PICTURE ========
banner("STEP 5 | COMMONALITY BY PROXY TERCILE")
print("The same decomposition as script 22, run separately in districts with")
print("low, middle and high proxy values.\n")

df = pd.concat([df, pd.DataFrame(
    {"tercile": pd.qcut(df["proxy"], 3, labels=["low", "mid", "high"])},
    index=df.index)], axis=1)

terc = []
for crop in (PRIMARY, CONTROL):
    print(f"{crop}")
    for t in ["low", "mid", "high"]:
        s = df[(df.crop == crop) & (df.tercile == t)].reset_index(drop=True)
        if len(s) < 120:
            print(f"  {t:5s} too few rows ({len(s)})")
            continue
        y = s[f"d_{TARGET}"].to_numpy(float)
        Zc = s[[f"d_{c}" for c in CONTROLS]].to_numpy(float)
        Xa = s[[f"d_{c}" for c in ERA_SOIL]].to_numpy(float)
        Xb = s[[f"d_{c}" for c in SMAP_SOIL]].to_numpy(float)
        if Zc.shape[1]:
            y = y - LinearRegression().fit(Zc, y).predict(Zc)
            Xa = Xa - LinearRegression().fit(Zc, Xa).predict(Zc)
            Xb = Xb - LinearRegression().fit(Zc, Xb).predict(Zc)
        c = commonality(y, Xa, Xb)
        print(f"  {t:5s} n={len(s):4d}  unique ERA5 {c['unique_a']:+.4f}   "
              f"unique SMAP {c['unique_b']:+.4f}   shared {c['shared']:+.4f}")
        terc.append({"crop": crop, "tercile": t, "n": len(s), **c})
    print()
T = pd.DataFrame(terc)
T.to_csv(DIR_TAB / "T23c_tercile_commonality.csv", index=False)

# ============================================================= 6. READING ====
banner("STEP 6 | READING")
key = R[R.term == "smap_x_proxy"]
for _, r in key.iterrows():
    print(f"  {r.crop:9s} smap x proxy = {r.beta:+.4f}  "
          f"[{r.ci_lo:+.4f}, {r.ci_hi:+.4f}]  sig: {r.significant}")
pos_sig = int(((key.beta > 0) & (key.significant == "yes")).sum())
print()
if pos_sig == len(key):
    print("Both crops show the interaction: SMAP contributes more where the")
    print("satellite and the land model diverge in the dry season. The")
    print("model-blindness explanation survives its first test.")
elif pos_sig >= 1:
    print("The interaction appears in one crop but not both. Report it as")
    print("partial support and lean on the direct irrigation test before")
    print("making the mechanism a headline claim.")
else:
    print("No interaction. The model-blindness explanation is NOT supported by")
    print("this test, and the reversal in script 22 needs a different account.")
    print("Candidates worth checking: L-band penetrates about 5 cm, so both")
    print("products infer the root zone by model in ways that may differ by")
    print("soil type; and wheat's shallower rooting may simply match the")
    print("surface layer the satellite constrains directly.")

print("\nThis test orders districts using a quantity built from the two products")
print("being compared. It is informative because the ordering is tested against")
print("YIELD, which neither product contains, but the definitive test remains")
print("district irrigation statistics.")

# ============================================================= 7. FIGURE =====
banner("STEP 7 | FIGURE")
if len(T):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), sharey=True)
    for ax, crop in zip(axes, (PRIMARY, CONTROL)):
        s = T[T.crop == crop].set_index("tercile").reindex(["low", "mid", "high"])
        i = np.arange(len(s))
        ax.bar(i - 0.2, s.unique_a, 0.4, label="unique ERA5-Land")
        ax.bar(i + 0.2, s.unique_b, 0.4, label="unique SMAP")
        ax.axhline(0, color="k", lw=.8)
        ax.set_xticks(i)
        ax.set_xticklabels(s.index)
        ax.set_xlabel("irrigation proxy tercile")
        ax.set_title(crop, fontsize=10)
        ax.legend(fontsize=7)
    axes[0].set_ylabel("unique explained variance")
    fig.suptitle("F23  Does the satellite matter more where the land model is blind?",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(DIR_FIG / "F23_irrigation_proxy.png", dpi=170)
    plt.close(fig)
    print(f"figure -> {DIR_FIG / 'F23_irrigation_proxy.png'}")

banner("SCRIPT 23 COMPLETE")
print("Done.")
