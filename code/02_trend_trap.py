"""
================================================================================
SCRIPT 02 - THE TREND TRAP AND THE VALIDATION GAP      [tests H-M1]
Project : Conditional value of satellite soil moisture for crop yield prediction

QUESTION
How much of the predictive skill reported in the district-scale crop-yield
literature survives once (a) the technology trend and between-district mean
differences are removed from the target, and (b) the validation design stops
leaking spatial and temporal structure into the training set?

DESIGN
Models are given NO environmental information whatsoever - only the year and
the district identifier. Any skill they achieve is therefore an upper bound on
what can be obtained without climate, soil or remote-sensing data. That number
is the benchmark every later model must beat to be scientifically meaningful.

Four validation designs are compared:
  RANDOM   5-fold, shuffled          - leaks both space and time
  LOYO     leave-one-year-out        - blocks time only
  LOSO     leave-one-state-out       - blocks space only
  NESTED   spatial x temporal blocks - blocks both (the honest estimate)

Three target definitions are compared: raw yield, absolute anomaly, relative
anomaly. The difference between the corners of this matrix is the result.

Input   : data/processed/panel_v2.csv   (from script 01 v2)
Outputs : outputs/tables/T02*.csv
          outputs/figures/F02*.png
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error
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
TARGETS = {"raw_yield": "yield_kg_ha",
           "anom_abs": "anom_abs_lin",
           "anom_rel": "anom_rel_lin"}
SEED = 42
N_SPATIAL_BLOCKS = 5
N_TEMPORAL_BLOCKS = 6
MIN_TEST = 25            # skip folds with too few test rows to score reliably


def banner(t):
    print("\n" + "=" * 88)
    print(t)
    print("=" * 88)


def fit_predict(tr, te, tcol):
    """Fit the information-free benchmark and predict the held-out rows.

    The model is given exactly two pieces of information and nothing else:
      1. the year, which carries the technology trend;
      2. a district-level encoding of the target, computed ONLY from training
         rows, which carries the between-district mean difference.

    The encoding is done out-of-fold rather than by passing the district id as
    a categorical feature, for two reasons. It avoids the 255-category limit of
    the histogram booster, and more importantly it cannot leak: a district's
    level is learned from training seasons alone. Districts absent from the
    training fold fall back to their state mean, then to the global training
    mean, which is what an operational model would have to do.
    """
    d_map = tr.groupby("district_id")[tcol].mean()
    s_map = tr.groupby("state")[tcol].mean()
    g_mean = tr[tcol].mean()

    def enc(df):
        e = df["district_id"].map(d_map)
        e = e.fillna(df["state"].map(s_map))
        return e.fillna(g_mean).to_numpy(float)

    Xtr = np.column_stack([tr["year"].to_numpy(float), enc(tr)])
    Xte = np.column_stack([te["year"].to_numpy(float), enc(te)])

    m = HistGradientBoostingRegressor(
        max_depth=4, max_iter=300, learning_rate=0.06,
        min_samples_leaf=20, l2_regularization=1.0, random_state=SEED)
    m.fit(Xtr, tr[tcol].to_numpy(float))
    return m.predict(Xte)


def score(y_true, y_pred):
    return (r2_score(y_true, y_pred),
            float(np.sqrt(mean_squared_error(y_true, y_pred))))


# ================================================================== LOAD ======
banner("STEP 1 | LOAD PANEL")

if not PANEL.exists():
    raise FileNotFoundError(f"{PANEL} not found. Run script 01 v2 first.")
panel = pd.read_csv(PANEL)
print(f"rows {len(panel)}   crops {panel.crop.nunique()}   "
      f"districts {panel.district_id.nunique()}   states {panel.state.nunique()}")
print(f"seasons {panel.year.min()}-{panel.year.max()}")

# Spatial blocks: states grouped so that whole regions are held out together,
# which prevents a neighbouring district from standing in for the test unit.
states = sorted(panel.state.unique())
rng = np.random.default_rng(SEED)
perm = rng.permutation(len(states))
state_block = {s: int(perm[i] % N_SPATIAL_BLOCKS) for i, s in enumerate(states)}
panel["sblock"] = panel.state.map(state_block)

years = np.sort(panel.year.unique())
edges = np.array_split(years, N_TEMPORAL_BLOCKS)
year_block = {int(y): i for i, grp in enumerate(edges) for y in grp}
panel["tblock"] = panel.year.map(year_block)

print(f"spatial blocks : {N_SPATIAL_BLOCKS} (states grouped)")
print(f"temporal blocks: {N_TEMPORAL_BLOCKS} -> "
      f"{[f'{g.min()}-{g.max()}' for g in edges]}")

# ============================================================ EXPERIMENT ======
banner("STEP 2 | SKILL MATRIX  (no environmental information in any model)")
print("Features given to the model: YEAR and DISTRICT ID. Nothing else.\n")

results = []
for crop in CROPS:
    sub = panel[panel.crop == crop].dropna(subset=list(TARGETS.values())).copy()
    sub = sub.reset_index(drop=True)
    if len(sub) < 200:
        print(f"  {crop}: too few rows, skipped")
        continue

    for tname, tcol in TARGETS.items():
        y = sub[tcol].to_numpy(float)

        # ---- RANDOM 5-fold (leaks space and time) ----------------------------
        idx = rng.permutation(len(sub))
        folds = np.array_split(idx, 5)
        yt, yp = [], []
        for k in range(5):
            te_i = folds[k]
            tr_i = np.concatenate([folds[j] for j in range(5) if j != k])
            yp.append(fit_predict(sub.iloc[tr_i], sub.iloc[te_i], tcol))
            yt.append(y[te_i])
        r2, rmse = score(np.concatenate(yt), np.concatenate(yp))
        results.append({"crop": crop, "target": tname, "validation": "RANDOM",
                        "r2": r2, "rmse": rmse, "n_folds": 5})

        # ---- LOYO (blocks time) ---------------------------------------------
        yt, yp = [], []
        for yr in np.sort(sub.year.unique()):
            te_m = (sub.year == yr).to_numpy()
            if te_m.sum() < MIN_TEST:
                continue
            yp.append(fit_predict(sub[~te_m], sub[te_m], tcol))
            yt.append(y[te_m])
        if yt:
            r2, rmse = score(np.concatenate(yt), np.concatenate(yp))
            results.append({"crop": crop, "target": tname, "validation": "LOYO",
                            "r2": r2, "rmse": rmse, "n_folds": len(yt)})

        # ---- LOSO (blocks space) --------------------------------------------
        yt, yp = [], []
        for st in sorted(sub.state.unique()):
            te_m = (sub.state == st).to_numpy()
            if te_m.sum() < MIN_TEST or (~te_m).sum() < MIN_TEST:
                continue
            yp.append(fit_predict(sub[~te_m], sub[te_m], tcol))
            yt.append(y[te_m])
        if yt:
            r2, rmse = score(np.concatenate(yt), np.concatenate(yp))
            results.append({"crop": crop, "target": tname, "validation": "LOSO",
                            "r2": r2, "rmse": rmse, "n_folds": len(yt)})

        # ---- NESTED spatial x temporal (blocks both) ------------------------
        yt, yp = [], []
        for sb in range(N_SPATIAL_BLOCKS):
            for tb in range(N_TEMPORAL_BLOCKS):
                te_m = ((sub.sblock == sb) & (sub.tblock == tb)).to_numpy()
                tr_m = ((sub.sblock != sb) & (sub.tblock != tb)).to_numpy()
                if te_m.sum() < MIN_TEST or tr_m.sum() < 200:
                    continue
                yp.append(fit_predict(sub[tr_m], sub[te_m], tcol))
                yt.append(y[te_m])
        if yt:
            r2, rmse = score(np.concatenate(yt), np.concatenate(yp))
            results.append({"crop": crop, "target": tname, "validation": "NESTED",
                            "r2": r2, "rmse": rmse, "n_folds": len(yt)})

        done = [r for r in results if r["crop"] == crop and r["target"] == tname]
        line = "  ".join(f"{d['validation']}={d['r2']:6.3f}" for d in done)
        missing = {"RANDOM", "LOYO", "LOSO", "NESTED"} - {d["validation"] for d in done}
        note = f"   [not computable: {', '.join(sorted(missing))}]" if missing else ""
        print(f"  {crop:10s} {tname:10s}  {line}{note}")

    if sub.state.nunique() < 2:
        print(f"  NOTE: {crop} has only one state, so LOSO and NESTED cannot be")
        print("        computed. Spatial blocking requires several states.")

res = pd.DataFrame(results)
res.to_csv(DIR_TAB / "T02a_skill_matrix.csv", index=False)

# ================================================================ REPORT ======
banner("STEP 3 | SKILL MATRIX (R2)")
for crop in CROPS:
    sub = res[res.crop == crop]
    if len(sub) == 0:
        continue
    piv = sub.pivot(index="target", columns="validation", values="r2")
    piv = piv.reindex(index=list(TARGETS), columns=["RANDOM", "LOYO", "LOSO", "NESTED"])
    print(f"\n{crop}")
    print(piv.round(3).to_string())

banner("STEP 4 | THE TWO GAPS")

gaps = []
for crop in CROPS:
    sub = res[res.crop == crop]
    if len(sub) == 0:
        continue

    def get(t, v):
        s = sub[(sub.target == t) & (sub.validation == v)]
        return float(s.r2.iloc[0]) if len(s) else np.nan

    raw_rand = get("raw_yield", "RANDOM")
    raw_nest = get("raw_yield", "NESTED")
    rel_rand = get("anom_rel", "RANDOM")
    rel_nest = get("anom_rel", "NESTED")

    print(f"\n{crop}")
    if np.isnan(raw_nest):
        print("  NESTED not available (needs >= 2 states); reporting LOYO instead.")
        raw_nest = get("raw_yield", "LOYO")
        rel_nest = get("anom_rel", "LOYO")
        label = "LOYO"
    else:
        label = "NESTED"
    print(f"  A. TARGET GAP   raw yield vs relative anomaly, both under RANDOM")
    print(f"     R2 {raw_rand:6.3f}  ->  {rel_rand:6.3f}    difference {raw_rand - rel_rand:6.3f}")
    print(f"  B. VALIDATION GAP  RANDOM vs {label}, both on raw yield")
    print(f"     R2 {raw_rand:6.3f}  ->  {raw_nest:6.3f}    difference {raw_rand - raw_nest:6.3f}")
    print(f"  C. COMBINED     raw/RANDOM vs anomaly/{label}")
    print(f"     R2 {raw_rand:6.3f}  ->  {rel_nest:6.3f}    difference {raw_rand - rel_nest:6.3f}")
    gaps.append({"crop": crop, "raw_random": raw_rand, "raw_nested": raw_nest,
                 "rel_random": rel_rand, "rel_nested": rel_nest,
                 "target_gap": raw_rand - rel_rand,
                 "validation_gap": raw_rand - raw_nest,
                 "combined_gap": raw_rand - rel_nest})
pd.DataFrame(gaps).to_csv(DIR_TAB / "T02b_gaps.csv", index=False)

print("\nINTERPRETATION")
print("  The RANDOM / raw-yield corner is what much of the literature reports.")
print("  No model above was given any environmental predictor, so whatever skill")
print("  appears in that corner is produced entirely by the technology trend and")
print("  by between-district mean differences. The NESTED / anomaly corner is the")
print("  floor that a genuine environmental signal has to beat.")

# =============================================================== FIGURES ======
banner("STEP 5 | FIGURES")

fig, axes = plt.subplots(1, len(CROPS), figsize=(6.2 * len(CROPS), 4.4), squeeze=False)
for ax, crop in zip(axes[0], CROPS):
    sub = res[res.crop == crop]
    if len(sub) == 0:
        continue
    order = ["RANDOM", "LOYO", "LOSO", "NESTED"]
    w, idx = 0.26, np.arange(len(order))
    for i, t in enumerate(TARGETS):
        vals = [sub[(sub.target == t) & (sub.validation == v)].r2.mean() for v in order]
        ax.bar(idx + (i - 1) * w, vals, w, label=t)
    ax.axhline(0, color="k", lw=.8)
    ax.set_xticks(idx)
    ax.set_xticklabels(order, fontsize=8)
    ax.set_ylabel("R2")
    ax.set_title(f"{crop}", fontsize=10)
    ax.legend(fontsize=7)
fig.suptitle("F02a  Apparent skill with NO environmental predictors\n"
             "(target definition x validation design)", fontsize=10)
fig.tight_layout()
fig.savefig(DIR_FIG / "F02a_trend_trap.png", dpi=170)
plt.close(fig)
print(f"figures -> {DIR_FIG}")

banner("SCRIPT 02 COMPLETE")
print("Done.")
