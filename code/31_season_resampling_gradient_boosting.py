"""
================================================================================
SCRIPT 31 - SEASON RESAMPLING FOR GRADIENT BOOSTING        [Section 4.6]

Script 30 resamples seasons for the ridge models. This script does the same for
gradient boosting: the change in R2 when soil water is added after the canopy
(climate + demand + canopy, with and without soil water), nested validation,
with 95% intervals from resampling whole seasons. Both crops share each
resample, so the interval of their difference is paired.

Model settings, feature blocks and folds are those of script 27.

Input   : data/processed/analysis_dataset_rabi.csv   (script 25)
Output  : outputs/tables/T31_season_resampling_gbm.csv
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
F_IN = ROOT / "data" / "processed" / "analysis_dataset_rabi.csv"
DIR_TAB = ROOT / "outputs" / "tables"
DIR_TAB.mkdir(parents=True, exist_ok=True)

TARGET = "anom_rel_spl"
SEED, N_BOOT = 42, 2000
N_SBLOCK, N_TBLOCK, MIN_TEST, MIN_TRAIN = 5, 4, 20, 150
CROPS = ("CHICKPEA", "WHEAT")

CLIM = ["w3_repro_tmean_c", "w4_matur_heat_excess", "w2_veg_precip_mm",
        "season_precip_mm", "w3_repro_vpd_max_kpa", "season_srad_mj_day"]
DEMAND = ["season_pet_mm", "season_water_deficit_mm"]
VEG = ["revi_peak", "rndvi_integral", "rndvi_feb", "rndvi_amplitude"]
SOIL = ["w1_presow_sm_rootzone", "w3_repro_sm_rootzone", "sm_depletion"]
BASE = [f"z_{c}" for c in CLIM + DEMAND + VEG]
FULL = BASE + [f"z_{c}" for c in SOIL]


def nested_predictions(s, feats):
    X, y = s[feats].to_numpy(float), s[TARGET].to_numpy(float)
    p = np.full(len(s), np.nan)
    for a in range(N_SBLOCK):
        for b in range(N_TBLOCK):
            te = ((s.sblock == a) & (s.tblock == b)).to_numpy()
            tr = ((s.sblock != a) & (s.tblock != b)).to_numpy()
            if te.sum() < MIN_TEST or tr.sum() < MIN_TRAIN:
                continue
            m = HistGradientBoostingRegressor(
                max_depth=3, max_iter=300, learning_rate=0.05,
                min_samples_leaf=30, l2_regularization=2.0,
                early_stopping=False, random_state=SEED)
            p[te] = m.fit(X[tr], y[tr]).predict(X[te])
    return p


def gain(v):
    return r2_score(v[:, 0], v[:, 2]) - r2_score(v[:, 0], v[:, 1])


if not F_IN.exists():
    raise SystemExit(f"Missing {F_IN}. Run script 25 first.")
df = pd.read_csv(F_IN)

val, by_season = [], []
for crop in CROPS:
    s = df[df.crop == crop].reset_index(drop=True)
    f = pd.DataFrame({"y": s[TARGET], "lo": nested_predictions(s, BASE),
                      "hi": nested_predictions(s, FULL),
                      "season": s.year}).dropna()
    val.append(f[["y", "lo", "hi"]].to_numpy())
    by_season.append(f.reset_index(drop=True).groupby("season").indices)

seasons = np.array(sorted(by_season[0]))
r = np.random.default_rng(SEED)
boot = np.empty((N_BOOT, 2))
for b in range(N_BOOT):
    take = r.choice(seasons, len(seasons))
    for j in (0, 1):
        boot[b, j] = gain(val[j][np.concatenate([by_season[j][k] for k in take])])

obs = [gain(v) for v in val]
obs.append(obs[0] - obs[1])
ci = np.percentile(np.column_stack([boot, boot[:, 0] - boot[:, 1]]),
                   [2.5, 97.5], axis=0)
out = pd.DataFrame({"model": "gbm", "design": "NESTED",
                    "added": "soil_block", "resampled_unit": "season",
                    "crop": CROPS + ("CHICKPEA minus WHEAT",),
                    "delta_r2": obs, "ci_lo": ci[0], "ci_hi": ci[1]})
out.to_csv(DIR_TAB / "T31_season_resampling_gbm.csv", index=False)
print(out.round(4).to_string(index=False))
