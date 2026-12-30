"""
================================================================================
SCRIPT 30 - ROBUSTNESS CHECKS QUOTED IN SECTIONS 3.3, 3.7 AND 4.6

What is recomputed, always for the contrast "soil water added after the canopy"
(climate + demand + canopy, with and without soil water):

  T30a  the contrast under leave-one-year-out, leave-one-state-out and nested
        validation, resampling districts, seasons or states in the bootstrap,
        for the full soil-water block and for pre-sowing water alone (ridge)
  T30b  the contrast under the four alternative detrending specifications,
        nested validation, with a district bootstrap (ridge)
  T30c  root mean squared error of the full ridge model against a zero-anomaly
        forecast, nested validation

Model settings, feature blocks and folds are those of script 27. The bootstrap
expresses the change in squared error relative to the total sum of squares of
each resample, which is the change in R2.

Input   : data/processed/analysis_dataset_rabi.csv   (script 25)
Outputs : outputs/tables/T30a_validation_and_resampling.csv
          outputs/tables/T30b_detrending_specifications.csv
          outputs/tables/T30c_rmse.csv
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
F_IN = ROOT / "data" / "processed" / "analysis_dataset_rabi.csv"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_TAB.mkdir(parents=True, exist_ok=True)

SEED, N_BOOT = 42, 2000
N_SBLOCK, N_TBLOCK, MIN_TEST, MIN_TRAIN = 5, 4, 20, 150
CROPS = ("CHICKPEA", "WHEAT")

CLIM = ["w3_repro_tmean_c", "w4_matur_heat_excess", "w2_veg_precip_mm",
        "season_precip_mm", "w3_repro_vpd_max_kpa", "season_srad_mj_day"]
DEMAND = ["season_pet_mm", "season_water_deficit_mm"]
VEG = ["revi_peak", "rndvi_integral", "rndvi_feb", "rndvi_amplitude"]
SOIL = ["w1_presow_sm_rootzone", "w3_repro_sm_rootzone", "sm_depletion"]
BASE = [f"z_{c}" for c in CLIM + DEMAND + VEG]
ADDED = {"soil_block": [f"z_{c}" for c in SOIL],
         "presowing_only": [f"z_{SOIL[0]}"]}


def splits(s, design):
    if design in ("LOYO", "LOSO"):
        key = s["year" if design == "LOYO" else "state"]
        return [((key != v).to_numpy(), (key == v).to_numpy())
                for v in sorted(key.unique())]
    return [(((s.sblock != a) & (s.tblock != b)).to_numpy(),
             ((s.sblock == a) & (s.tblock == b)).to_numpy())
            for a in range(N_SBLOCK) for b in range(N_TBLOCK)]


def oof(s, feats, target, design):
    X, y = s[feats].to_numpy(float), s[target].to_numpy(float)
    p = np.full(len(s), np.nan)
    for tr, te in splits(s, design):
        if te.sum() < MIN_TEST or tr.sum() < MIN_TRAIN:
            continue
        m = make_pipeline(StandardScaler(),
                          RidgeCV(alphas=np.logspace(-2, 4, 25)))
        p[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return p


def frame(df, crop, target, design, added):
    s = df[(df.crop == crop) & df[target].notna()].reset_index(drop=True)
    return pd.DataFrame({
        "y": s[target], "lo": oof(s, BASE, target, design),
        "hi": oof(s, BASE + ADDED[added], target, design),
        "district": s.district_id, "season": s.year, "state": s.state}).dropna()


def delta(v):
    y, lo, hi = v.T
    return (((y - lo) ** 2).sum() - ((y - hi) ** 2).sum()) / \
        ((y - y.mean()) ** 2).sum()


def paired_bootstrap(frames, unit):
    """Both crops share each resample, so their difference is paired."""
    r = np.random.default_rng(SEED)
    units = np.array(sorted(set().union(*(set(f[unit]) for f in frames))))
    idx = [f.groupby(unit).indices for f in frames]
    val = [f[["y", "lo", "hi"]].to_numpy() for f in frames]
    out = np.empty((N_BOOT, 2))
    for b in range(N_BOOT):
        take = r.choice(units, len(units))
        for j in (0, 1):
            i = np.concatenate([idx[j][k] for k in take if k in idx[j]])
            out[b, j] = delta(val[j][i])
    return np.column_stack([out, out[:, 0] - out[:, 1]])


def rows_for(df, target, design, added, units):
    fr = [frame(df, c, target, design, added) for c in CROPS]
    obs = [delta(f[["y", "lo", "hi"]].to_numpy()) for f in fr]
    obs.append(obs[0] - obs[1])
    rows = []
    for unit in units:
        ci = np.percentile(paired_bootstrap(fr, unit), [2.5, 97.5], axis=0)
        for j, what in enumerate(CROPS + ("CHICKPEA minus WHEAT",)):
            rows.append({"target": target, "design": design, "added": added,
                         "resampled_unit": unit, "crop": what,
                         "delta_r2": obs[j], "ci_lo": ci[0, j],
                         "ci_hi": ci[1, j]})
    return rows, fr


if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 25 first.")
df = pd.read_csv(F_IN)
missing = [c for c in BASE + ADDED["soil_block"] + ["sblock", "tblock"]
           if c not in df.columns]
if missing:
    raise SystemExit(f"Columns absent: {missing}")

a, rmse = [], []
for design in ("LOYO", "LOSO", "NESTED"):
    for added in ADDED:
        r, fr = rows_for(df, "anom_rel_spl", design, added,
                         ("district", "season", "state"))
        a += r
        if design == "NESTED" and added == "soil_block":
            for c, f in zip(CROPS, fr):
                rmse.append({"crop": c, "n": len(f),
                             "rmse_zero_forecast": np.sqrt((f.y ** 2).mean()),
                             "rmse_full_ridge":
                                 np.sqrt(((f.y - f.hi) ** 2).mean())})
b = []
for spec in ("spl", "lin", "quad", "ma", "loess"):
    b += rows_for(df, f"anom_rel_{spec}", "NESTED", "soil_block",
                  ("district",))[0]

for name, rows in (("T30a_validation_and_resampling", a),
                   ("T30b_detrending_specifications", b), ("T30c_rmse", rmse)):
    t = pd.DataFrame(rows)
    t.to_csv(DIR_TAB / f"{name}.csv", index=False)
    print(f"\n{name}\n{t.round(3).to_string(index=False)}")
