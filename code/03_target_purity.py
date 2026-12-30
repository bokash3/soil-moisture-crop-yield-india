"""
================================================================================
SCRIPT 03 - TARGET PURITY: CHOOSING THE DETRENDING SPECIFICATION
Project : Conditional value of satellite soil moisture for crop yield prediction

THE PROBLEM
The standard two-step approach (detrend, then model climate) is circular: an
unbiased technology trend cannot be estimated without already controlling for
climate. The literature offers no non-circular rule for choosing among
detrending specifications, so the choice is usually left unstated - even
though script 02 showed the resulting target can differ enough to change any
reported skill substantially.

THE CRITERION PROPOSED HERE
A well-specified anomaly should contain NO information recoverable from the
district identity and the season alone. So each candidate specification is
scored by the skill an information-free benchmark (year + out-of-fold district
level, no environmental predictors) still achieves against it. The
specification whose R2 sits closest to zero has left the least identity and
trend structure behind, and is therefore the cleanest target.

The rule never touches climate, soil or remote-sensing data, so it does not
reproduce the circularity it is meant to avoid.

Two supporting diagnostics are reported: the residual within-district trend
slope, which a good specification drives to zero, and the anomaly dispersion,
which shows how much real variability each specification preserves.

Input   : data/processed/panel_v2.csv
Outputs : outputs/tables/T03*.csv, outputs/figures/F03*.png
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ------------------------------------------------------------------ CONFIG ---
ROOT = Path(__file__).resolve().parents[1]
PANEL = ROOT / "data" / "processed" / "panel_v2.csv"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_FIG = ROOT / "outputs" / "figures"
for d in (DIR_TAB, DIR_FIG):
    d.mkdir(parents=True, exist_ok=True)

CROPS = ["CHICKPEA", "WHEAT"]
METHODS = ["lin", "quad", "spl", "ma", "loess"]
SEED = 42
MIN_TEST = 25
rng = np.random.default_rng(SEED)


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


def fit_predict(tr, te, tcol):
    """Information-free benchmark: year + out-of-fold district level only."""
    d_map = tr.groupby("district_id")[tcol].mean()
    s_map = tr.groupby("state")[tcol].mean()
    g = tr[tcol].mean()

    def enc(df):
        e = df["district_id"].map(d_map)
        e = e.fillna(df["state"].map(s_map))
        return e.fillna(g).to_numpy(float)

    Xtr = np.column_stack([tr["year"].to_numpy(float), enc(tr)])
    Xte = np.column_stack([te["year"].to_numpy(float), enc(te)])
    m = HistGradientBoostingRegressor(max_depth=4, max_iter=300,
                                      learning_rate=0.06, min_samples_leaf=20,
                                      l2_regularization=1.0, random_state=SEED)
    m.fit(Xtr, tr[tcol].to_numpy(float))
    return m.predict(Xte)


def free_skill(sub, tcol):
    """R2 of the information-free benchmark under RANDOM and LOYO."""
    y = sub[tcol].to_numpy(float)

    idx = rng.permutation(len(sub))
    folds = np.array_split(idx, 5)
    yt, yp = [], []
    for k in range(5):
        te_i = folds[k]
        tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
        yp.append(fit_predict(sub.iloc[tr_i], sub.iloc[te_i], tcol))
        yt.append(y[te_i])
    r2_rand = r2_score(np.concatenate(yt), np.concatenate(yp))

    yt, yp = [], []
    for yr in np.sort(sub.year.unique()):
        m = (sub.year == yr).to_numpy()
        if m.sum() < MIN_TEST:
            continue
        yp.append(fit_predict(sub[~m], sub[m], tcol))
        yt.append(y[m])
    r2_loyo = r2_score(np.concatenate(yt), np.concatenate(yp)) if yt else np.nan
    return r2_rand, r2_loyo


def residual_trend(sub, tcol):
    """Mean absolute within-district slope of the anomaly on year (%/yr)."""
    sl = []
    for _, g in sub.groupby("district_id"):
        if len(g) < 10:
            continue
        g = g.sort_values("year")
        sl.append(np.polyfit(g.year.to_numpy(float), g[tcol].to_numpy(float), 1)[0])
    return float(np.mean(np.abs(sl))) if sl else np.nan


# =================================================================== RUN ======
banner("STEP 1 | LOAD")
if not PANEL.exists():
    raise FileNotFoundError(f"{PANEL} not found. Run script 01 v2 first.")
panel = pd.read_csv(PANEL)
print(f"rows {len(panel)}  districts {panel.district_id.nunique()}  "
      f"states {panel.state.nunique()}  seasons {panel.year.min()}-{panel.year.max()}")

banner("STEP 2 | PURITY OF EACH DETRENDING SPECIFICATION")
print("Lower |R2| means less identity/trend structure left in the target.\n")

rows = []
for crop in CROPS:
    cols = [f"anom_rel_{m}" for m in METHODS]
    sub = panel[panel.crop == crop].dropna(subset=cols).reset_index(drop=True)
    if len(sub) < 200:
        print(f"  {crop}: too few rows, skipped")
        continue
    print(f"{crop}  (n={len(sub)}, districts={sub.district_id.nunique()})")
    print(f"  {'method':8s} {'R2_random':>10s} {'R2_loyo':>9s} "
          f"{'|resid slope|':>14s} {'anomaly SD':>11s}")
    for m in METHODS:
        tcol = f"anom_rel_{m}"
        r_rand, r_loyo = free_skill(sub, tcol)
        slope = residual_trend(sub, tcol)
        sd = float(sub[tcol].std())
        print(f"  {m:8s} {r_rand:10.3f} {r_loyo:9.3f} {slope:14.4f} {sd:10.2f}%")
        rows.append({"crop": crop, "method": m, "r2_random": r_rand,
                     "r2_loyo": r_loyo, "abs_resid_slope": slope,
                     "anomaly_sd_pct": sd, "purity": abs(r_rand)})
    print()

res = pd.DataFrame(rows)
res.to_csv(DIR_TAB / "T03a_target_purity.csv", index=False)

# ============================================================ RECOMMEND ======
banner("STEP 3 | RECOMMENDED PRIMARY TARGET")

best = {}
for crop in CROPS:
    s = res[res.crop == crop]
    if len(s) == 0:
        continue
    b = s.loc[s.purity.idxmin()]
    worst = s.loc[s.purity.idxmax()]
    best[crop] = b.method
    print(f"{crop}")
    print(f"  cleanest : anom_rel_{b.method:6s}  free R2 = {b.r2_random:+.3f}  "
          f"|resid slope| = {b.abs_resid_slope:.4f}  SD = {b.anomaly_sd_pct:.1f}%")
    print(f"  dirtiest : anom_rel_{worst.method:6s}  free R2 = {worst.r2_random:+.3f}")
    print(f"  spread in free skill across specifications: "
          f"{s.purity.max() - s.purity.min():.3f}\n")

if len(best) == len(CROPS) and len(set(best.values())) == 1:
    print(f"The same specification wins for every crop: anom_rel_{list(best.values())[0]}")
    print("Use it as the primary target and carry the other four as sensitivity runs.")
elif best:
    print("Specifications differ by crop:", ", ".join(f"{k} -> {v}" for k, v in best.items()))
    print("Options: (a) use each crop's own cleanest target and say so in Methods,")
    print("or (b) use one shared specification for comparability and report the")
    print("purity cost. For a paired crop contrast, (b) is usually safer because")
    print("the crops must be treated identically.")
pd.DataFrame([{"crop": k, "recommended_target": f"anom_rel_{v}"}
              for k, v in best.items()]).to_csv(
    DIR_TAB / "T03b_recommended_target.csv", index=False)

# ============================================================== FIGURE =======
banner("STEP 4 | FIGURE")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
for crop in CROPS:
    s = res[res.crop == crop]
    if len(s) == 0:
        continue
    axes[0].plot(s.method, s.r2_random, "o-", label=f"{crop} RANDOM")
    axes[0].plot(s.method, s.r2_loyo, "s--", alpha=.7, label=f"{crop} LOYO")
    axes[1].plot(s.method, s.anomaly_sd_pct, "o-", label=crop)
axes[0].axhline(0, color="k", lw=.8)
axes[0].set_ylabel("R2 of information-free benchmark")
axes[0].set_title("Purity: closer to zero is a cleaner target", fontsize=9)
axes[0].legend(fontsize=7)
axes[1].set_ylabel("anomaly SD (%)")
axes[1].set_title("Variability preserved by each specification", fontsize=9)
axes[1].legend(fontsize=7)
for a in axes:
    a.set_xlabel("detrending specification")
fig.suptitle("F03  Choosing the detrending specification without using climate data",
             fontsize=10)
fig.tight_layout()
fig.savefig(DIR_FIG / "F03_target_purity.png", dpi=170)
plt.close(fig)
print(f"figure -> {DIR_FIG / 'F03_target_purity.png'}")

banner("SCRIPT 03 COMPLETE")
print("Done.")
