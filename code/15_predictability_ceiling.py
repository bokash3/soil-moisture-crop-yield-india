"""
================================================================================
SCRIPT 15 - HOW PREDICTABLE IS THE TARGET AT ALL?
Project : Conditional value of satellite soil moisture for crop yield prediction

WHY THIS RUN EXISTS
Scripts 13 and 14 settled the method: within-district anomalies are the right
predictor representation, parsimony helps exactly where theory says it should,
and soil water adds significant skill beyond climate and demand. But absolute
skill under nested validation sits between 0.00 and 0.06.

Two very different worlds produce that number.

  WORLD 1  The signal is there and the model is missing it. More informative
           predictors - vegetation indices, cropland-weighted aggregation,
           satellite soil moisture - would raise skill substantially.

  WORLD 2  District yield anomalies are mostly idiosyncratic: local management,
           pests, prices, and sampling error in the crop-cutting estimates. No
           regional climate variable can explain what is not regionally shared,
           and 0.05 is close to the ceiling.

Which world we are in decides whether the next months go into more data or
into reframing the paper. Guessing would be expensive, so this script measures
it instead, using ORACLE predictors that no real model could ever have.

THE THREE CEILINGS
  common year        one number per season, shared by every district
  state x year       one number per state per season, a perfect regional
                     forecast: the best any regional driver could ever do
  district climatology  the district's own mean anomaly, which should be zero

The state-by-year oracle is the key one. It is fitted with the same nested
folds as the real models, so it is directly comparable, and it cannot be
beaten by any predictor that varies only at regional scale - which is exactly
what monthly reanalysis climate is.

Input   : data/processed/analysis_dataset.csv
Outputs : outputs/tables/T15_*.csv, outputs/figures/F15_*.png
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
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
N_SBLOCK, N_TBLOCK = 5, 6
MIN_TEST = 25


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD")
if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 11 first.")

df = pd.read_csv(F_IN)
df = df[df[TARGET].notna()].reset_index(drop=True)

rng = np.random.default_rng(SEED)
states = sorted(df.state.unique())
perm = rng.permutation(len(states))
years = np.sort(df.year.unique())
edges = np.array_split(years, N_TBLOCK)
df = pd.concat([df, pd.DataFrame({
    "sblock": df.state.map({s: int(perm[i] % N_SBLOCK) for i, s in enumerate(states)}),
    "tblock": df.year.map({int(y): i for i, g in enumerate(edges) for y in g}),
}, index=df.index)], axis=1)

print(f"rows {len(df)}   districts {df.district_id.nunique()}   "
      f"states {df.state.nunique()}   seasons {df.year.nunique()}")

# ================================================ 2. VARIANCE COMPONENTS ======
banner("STEP 2 | WHERE DOES ANOMALY VARIANCE LIVE?")
print("If most of it is idiosyncratic, no regional predictor can reach it.\n")

comp = []
for crop in (PRIMARY, CONTROL):
    s = df[df.crop == crop]
    y = s[TARGET]
    v_tot = y.var()
    year_eff = s.groupby("year")[TARGET].transform("mean")
    sy_eff = s.groupby(["state", "year"])[TARGET].transform("mean")
    dist_eff = s.groupby("district_id")[TARGET].transform("mean")

    v_year = year_eff.var()
    v_sy = sy_eff.var()
    v_dist = dist_eff.var()
    v_resid = (y - sy_eff).var()

    print(f"{crop}  (total variance {v_tot:.1f}, sd {np.sqrt(v_tot):.1f}%)")
    print(f"  common year effect      {100 * v_year / v_tot:5.1f}%")
    print(f"  state x year effect     {100 * v_sy / v_tot:5.1f}%   <- regional ceiling")
    print(f"  district mean (residual trend) {100 * v_dist / v_tot:5.1f}%")
    print(f"  idiosyncratic remainder {100 * v_resid / v_tot:5.1f}%\n")
    comp.append({"crop": crop, "var_total": v_tot, "pct_year": 100 * v_year / v_tot,
                 "pct_state_year": 100 * v_sy / v_tot,
                 "pct_district": 100 * v_dist / v_tot,
                 "pct_idiosyncratic": 100 * v_resid / v_tot})
pd.DataFrame(comp).to_csv(DIR_TAB / "T15a_variance_components.csv", index=False)

# ============================================ 3. SPATIAL COHERENCE ============
banner("STEP 3 | ARE NEIGHBOURING DISTRICTS ANOMALOUS TOGETHER?")
print("Climate is spatially smooth. If anomalies are not, they are not climate.\n")

coh = []
for crop in (PRIMARY, CONTROL):
    s = df[df.crop == crop]
    wide = s.pivot_table(index="year", columns="district_id", values=TARGET)
    within, between = [], []
    cols = list(wide.columns)
    st_of = s.drop_duplicates("district_id").set_index("district_id").state.to_dict()
    cmat = wide.corr(min_periods=10)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            r = cmat.loc[a, b]
            if np.isnan(r):
                continue
            (within if st_of[a] == st_of[b] else between).append(r)
    print(f"{crop}")
    print(f"  mean correlation, same state      {np.mean(within):+.3f}  "
          f"(n={len(within)})")
    print(f"  mean correlation, different state {np.mean(between):+.3f}  "
          f"(n={len(between)})")
    print(f"  difference                        {np.mean(within) - np.mean(between):+.3f}\n")
    coh.append({"crop": crop, "r_within_state": float(np.mean(within)),
                "r_between_state": float(np.mean(between)),
                "n_within": len(within), "n_between": len(between)})
pd.DataFrame(coh).to_csv(DIR_TAB / "T15b_spatial_coherence.csv", index=False)

# ================================================= 4. ORACLE CEILINGS ========
banner("STEP 4 | ORACLE SKILL UNDER THE SAME NESTED FOLDS")
print("These predictors are not achievable: the year oracle is told the true")
print("mean anomaly of the test season, the state-year oracle the true mean of")
print("the test state in the test season. They bound what any regional driver")
print("could deliver. A real model cannot exceed them, and in practice should")
print("land well below.\n")


def nested_folds(sub):
    return [(((sub.sblock != a) & (sub.tblock != b)).to_numpy(),
             ((sub.sblock == a) & (sub.tblock == b)).to_numpy())
            for a in range(N_SBLOCK) for b in range(N_TBLOCK)]


rows = []
for crop in (PRIMARY, CONTROL):
    sub = df[df.crop == crop].reset_index(drop=True)
    y = sub[TARGET].to_numpy(float)

    oracles = {
        "zero (predict no anomaly)": lambda te: np.zeros(int(te.sum())),
        "common year oracle": lambda te: sub.loc[te].groupby("year")[TARGET]
            .transform("mean").to_numpy(),
        "state x year oracle": lambda te: sub.loc[te].groupby(["state", "year"])[TARGET]
            .transform("mean").to_numpy(),
    }
    print(f"{crop}")
    for name, fn in oracles.items():
        yt, yp = [], []
        for _, te in nested_folds(sub):
            if te.sum() < MIN_TEST:
                continue
            yp.append(fn(te))
            yt.append(y[te])
        r2 = r2_score(np.concatenate(yt), np.concatenate(yp))
        print(f"  {name:28s} R2 = {r2:+.4f}")
        rows.append({"crop": crop, "predictor": name, "r2": r2})
    print()

oc = pd.DataFrame(rows)
oc.to_csv(DIR_TAB / "T15c_oracle_ceiling.csv", index=False)

# ================================================== 5. WHAT IT MEANS =========
banner("STEP 5 | READING")

for crop in (PRIMARY, CONTROL):
    ceil = float(oc[(oc.crop == crop) &
                    (oc.predictor == "state x year oracle")].r2.iloc[0])
    idio = float(pd.DataFrame(comp).set_index("crop").loc[crop, "pct_idiosyncratic"])
    print(f"{crop}")
    print(f"  regional ceiling (state x year oracle) : R2 = {ceil:.3f}")
    print(f"  share of variance that is idiosyncratic: {idio:.1f}%")
    print(f"  best achieved so far (script 14)       : about 0.03 to 0.06")
    if ceil > 0.25:
        print("  -> Plenty of head-room. The signal is regionally shared and the")
        print("     models are failing to capture it. Better predictors are worth")
        print("     the effort: vegetation indices, cropland-weighted aggregation,")
        print("     satellite soil moisture.")
    elif ceil > 0.12:
        print("  -> Moderate head-room. Worth one more round of predictors, but")
        print("     the paper should be framed around incremental value and")
        print("     mechanism rather than around absolute accuracy.")
    else:
        print("  -> Little head-room. Even a perfect regional forecast explains")
        print("     little, so low model R2 is a property of the data, not a")
        print("     failure of the model. The honest framing is the incremental")
        print("     and methodological one, and the low ceiling itself becomes a")
        print("     result worth reporting.")
    print()

# ============================================================= 6. FIGURE =====
banner("STEP 6 | FIGURE")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
cdf = pd.DataFrame(comp).set_index("crop")
parts = ["pct_year", "pct_state_year", "pct_district", "pct_idiosyncratic"]
labels = ["common year", "state x year", "district mean", "idiosyncratic"]
x = np.arange(len(cdf))
for i, (p, lab) in enumerate(zip(parts, labels)):
    axes[0].bar(x + (i - 1.5) * 0.2, cdf[p], 0.2, label=lab)
axes[0].set_xticks(x)
axes[0].set_xticklabels(cdf.index, fontsize=9)
axes[0].set_ylabel("% of anomaly variance")
axes[0].set_title("Where the variance lives", fontsize=10)
axes[0].legend(fontsize=7)

piv = oc.pivot(index="predictor", columns="crop", values="r2")
piv.plot(kind="barh", ax=axes[1], legend=True)
axes[1].axvline(0, color="k", lw=.8)
axes[1].set_xlabel("R2 under nested folds")
axes[1].set_title("Oracle ceilings", fontsize=10)
axes[1].tick_params(labelsize=7)
fig.suptitle("F15  How predictable is a district yield anomaly at all?",
             fontsize=11)
fig.tight_layout()
fig.savefig(DIR_FIG / "F15_ceiling.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F15_ceiling.png'}")

banner("SCRIPT 15 COMPLETE")
print("Done.")
