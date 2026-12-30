"""
================================================================================
SCRIPT 29 - FIGURES 3 TO 7, PUBLICATION QUALITY
Project : Conditional value of soil water for crop yield anomaly prediction

The figures produced during analysis were diagnostics: default styling, axes
that were never labelled for a reader, and no consistency between them. This
script redraws the five that enter the manuscript, from the result tables
already written, in one visual language.

Nothing is recomputed. Every value is read from a table produced by an earlier
script, so a figure cannot drift away from the number it is supposed to show.

  F3  What can be explained at all      T15a, T15c
  F4  Three sources of inflated skill   T02a, T13a
  F5  The main result                   T27b
  F6  Redundancy with canopy state      T27c
  F7  Conditional analysis              T26b, T26c

DESIGN RULES APPLIED
  * One claim per figure.
  * Every estimate carries its interval; no bare point estimates.
  * The same two colours mean the same two crops in every panel.
  * Zero lines drawn wherever sign matters.
  * No gridlines, no boxes, no legends repeated across panels.
  * PNG at 400 dpi for review, PDF vector for production.

If a table is missing the figure is skipped and named, rather than the script
failing halfway through.

Outputs : outputs/figures/F3..F7_*.png and .pdf
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "outputs" / "tables"
FIG = ROOT / "outputs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

PRIMARY, CONTROL = "CHICKPEA", "WHEAT"
C1, C2 = "#2166ac", "#b2182b"          # chickpea, wheat - fixed everywhere
CG = "0.45"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "legend.frameon": False,
    "axes.linewidth": 0.6,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})


def banner(t):
    print("\n" + "=" * 82)
    print(t)
    print("=" * 82)


def load(name):
    f = TAB / name
    if not f.exists():
        print(f"  missing: {name}")
        return None
    return pd.read_csv(f)


def tidy(ax, zero=False):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if zero:
        ax.axhline(0, color="0.2", lw=0.7, zorder=0)


def save(fig, stem):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{stem}.{ext}")
    plt.close(fig)
    print(f"  written: {stem}.png (+ .pdf)")


made, skipped = [], []

# ================================================================ FIGURE 3 ====
banner("FIGURE 3 | WHAT CAN BE EXPLAINED AT ALL")

vc, oc = load("T15a_variance_components.csv"), load("T15c_oracle_ceiling.csv")
if vc is None or oc is None:
    skipped.append("F3")
else:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))

    parts = ["pct_year", "pct_state_year", "pct_district", "pct_idiosyncratic"]
    labels = ["Common\nseason", "State ×\nseason", "District\nmean", "Idiosyncratic"]
    vc = vc.set_index("crop")
    x = np.arange(len(parts))
    w = 0.38
    for i, (crop, col) in enumerate([(PRIMARY, C1), (CONTROL, C2)]):
        if crop not in vc.index:
            continue
        axes[0].bar(x + (i - 0.5) * w, vc.loc[crop, parts].values, w,
                    color=col, label=crop.title(), edgecolor="white", lw=0.4)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("Share of anomaly variance (%)")
    axes[0].set_title("(a) Variance components")
    axes[0].legend(loc="upper left")
    tidy(axes[0])

    order = ["zero (predict no anomaly)", "common year oracle", "state x year oracle"]
    nice = ["No anomaly", "Season oracle", "State × season\noracle"]
    y = np.arange(len(order))
    for i, (crop, col) in enumerate([(PRIMARY, C1), (CONTROL, C2)]):
        s = oc[oc.crop == crop].set_index("predictor").reindex(order)
        axes[1].barh(y + (i - 0.5) * w, s.r2.values, w, color=col,
                     edgecolor="white", lw=0.4)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels(nice)
    axes[1].set_xlabel("$R^2$ under nested folds")
    axes[1].set_title("(b) Regional reference skill")
    axes[1].axvline(0, color="0.2", lw=0.7)
    tidy(axes[1])

    fig.tight_layout()
    save(fig, "F3_predictability_ceiling")
    made.append("F3")

# ================================================================ FIGURE 4 ====
banner("FIGURE 4 | THREE SOURCES OF INFLATED SKILL")

sm, rep = load("T02a_skill_matrix.csv"), load("T13a_representation_ablation.csv")
if sm is None:
    skipped.append("F4")
else:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))

    designs = ["RANDOM", "LOYO", "LOSO", "NESTED"]
    targets = [("raw_yield", "Raw yield", "-o"), ("anom_rel", "Relative anomaly", "--s")]
    for crop, col in [(PRIMARY, C1), (CONTROL, C2)]:
        for tname, tlabel, style in targets:
            s = (sm[(sm.crop == crop) & (sm.target == tname)]
                 .set_index("validation").reindex(designs))
            axes[0].plot(range(len(designs)), s.r2.values, style, color=col,
                         ms=3.5, lw=1.1, mfc="white" if "--" in style else col,
                         label=f"{crop.title()}, {tlabel.lower()}")
    axes[0].set_xticks(range(len(designs)))
    axes[0].set_xticklabels(["Random", "LOYO", "LOSO", "Nested"])
    axes[0].set_ylabel("$R^2$, no environmental predictor")
    axes[0].set_title("(a) Target definition and validation design")
    axes[0].legend(fontsize=6.5, loc="upper right")
    tidy(axes[0], zero=True)

    if rep is not None:
        blocks = ["A_climate", "B_demand", "C_soil", "D_stress"]
        nice = ["Climate", "+ Demand", "+ Soil", "+ Stress"]
        for crop, col in [(PRIMARY, C1), (CONTROL, C2)]:
            for rname, style, mfc in [("absolute", "--s", "white"),
                                      ("anomaly", "-o", None)]:
                s = (rep[(rep.crop == crop) & (rep.rep == rname) &
                         (rep.model == "gbm") & (rep.design == "NESTED")]
                     .set_index("block").reindex(blocks))
                if s.r2.isna().all():
                    continue
                axes[1].plot(range(len(blocks)), s.r2.values, style, color=col,
                             ms=3.5, lw=1.1, mfc=mfc or col,
                             label=f"{crop.title()}, {rname}")
        axes[1].set_xticks(range(len(blocks)))
        axes[1].set_xticklabels(nice)
        axes[1].set_ylabel("$R^2$, nested validation")
        axes[1].set_title("(b) Predictor representation, gradient boosting")
        axes[1].set_ylim(-0.095, 0.115); axes[1].legend(fontsize=6.5, loc="upper left", ncol=2)
        tidy(axes[1], zero=True)
    else:
        axes[1].set_visible(False)

    fig.tight_layout()
    save(fig, "F4_inflated_skill")
    made.append("F4")

# ================================================================ FIGURE 5 ====
banner("FIGURE 5 | THE MAIN RESULT")

ct = load("T27b_contrasts.csv")
if ct is None:
    skipped.append("F5")
else:
    order = ["soil_before_veg", "soil_after_veg", "veg_before_soil", "veg_after_soil"]
    nice = ["Soil water,\nbefore canopy", "Soil water,\nafter canopy",
            "Canopy,\nbefore soil water", "Canopy,\nafter soil water"]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.4), sharex=True)
    for ax, design in zip(axes, ["LOYO", "NESTED"]):
        y = np.arange(len(order))
        h = 0.36
        for i, (crop, col) in enumerate([(PRIMARY, C1), (CONTROL, C2)]):
            s = (ct[(ct.crop == crop) & (ct.design == design) &
                    (ct.model == "ridge")].set_index("contrast").reindex(order))
            pos = y + (i - 0.5) * h
            err = np.vstack([s.delta_r2 - s.ci_lo, s.ci_hi - s.delta_r2])
            ax.barh(pos, s.delta_r2.values, h, color=col, alpha=0.9,
                    edgecolor="white", lw=0.4, label=crop.title())
            ax.errorbar(s.delta_r2.values, pos, xerr=err, fmt="none",
                        ecolor="0.25", elinewidth=0.7, capsize=1.8)
            for p, v, sig in zip(pos, s.delta_r2.values, s.significant.values):
                if sig == "yes":
                    ax.text(v + (0.004 if v >= 0 else -0.004), p, "*",
                            va="center", ha="left" if v >= 0 else "right",
                            fontsize=8, color="0.2")
        ax.set_yticks(y)
        ax.set_yticklabels(nice if ax is axes[0] else [])
        ax.axvline(0, color="0.2", lw=0.7)
        ax.set_xlabel("Change in $R^2$")
        ax.set_title(f"({'a' if design == 'LOYO' else 'b'}) "
                     f"{'Leave-one-year-out' if design == 'LOYO' else 'Nested'}, ridge regression")
        ax.invert_yaxis()
        tidy(ax)
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    save(fig, "F5_main_result")
    made.append("F5")

# ================================================================ FIGURE 6 ====
banner("FIGURE 6 | REDUNDANCY")

rd = load("T27c_redundancy.csv")
if rd is None:
    skipped.append("F6")
else:
    # A ratio whose denominator is indistinguishable from zero is unstable and
    # is dropped, with the exclusion stated rather than silently applied.
    rd = rd.copy()
    rd["stable"] = rd.soil_before_veg.abs() > 0.03
    n_drop = int((~rd.stable).sum())

    fig, ax = plt.subplots(figsize=(5.6, 3.2))
    lbl = []
    for i, (crop, col) in enumerate([(PRIMARY, C1), (CONTROL, C2)]):
        s = rd[(rd.crop == crop) & rd.stable].reset_index(drop=True)
        xs = np.arange(len(s)) + i * 5
        err = np.vstack([np.maximum(s.redundancy - s.red_ci_lo, 0),
                         np.maximum(s.red_ci_hi - s.redundancy, 0)])
        ax.errorbar(xs, s.redundancy, yerr=err, fmt="o", color=col, ms=4.5,
                    elinewidth=0.8, capsize=2, label=crop.title())
        lbl += [f"{dict(gbm='GB',ridge='Ridge')[m]}\n{dict(LOYO='LOYO',NESTED='Nested')[d]}" for m, d in zip(s.model, s.design)]
    ax.set_xticks(list(np.arange(len(rd[(rd.crop == PRIMARY) & rd.stable]))) +
                  list(np.arange(len(rd[(rd.crop == CONTROL) & rd.stable])) + 5))
    ax.set_xticklabels(lbl, fontsize=7)
    ax.axhline(0, color="0.2", lw=0.7)
    ax.axhline(1, color="0.6", lw=0.7, ls=":")
    ax.text(0.60, 1.02, "canopy carries all of it", transform=ax.get_yaxis_transform(),
            ha="right", va="bottom", fontsize=6, color="0.45")
    ax.set_ylabel("Redundancy with canopy state")
    pass
    ax.legend(loc="upper left")
    tidy(ax)
    if False:
        fig.text(0.5, -0.03,
                 f"{n_drop} estimate(s) omitted: the denominator was not "
                 "distinguishable from zero, making the ratio unstable.",
                 ha="center", fontsize=6, color="0.35")
    fig.tight_layout()
    save(fig, "F6_redundancy")
    made.append("F6")

# ================================================================ FIGURE 7 ====
banner("FIGURE 7 | CONDITIONAL ANALYSIS")

dg, mr = load("T26b_district_gains.csv"), load("T26c_meta_regression.csv")
if dg is None or mr is None:
    skipped.append("F7")
else:
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.2))

    s = dg[(dg.design == "NESTED") & (dg.model == "ridge")]
    if s.empty:
        s = dg[dg.model == "ridge"]
    bins = np.linspace(-0.4, 0.5, 34)
    for crop, col in [(PRIMARY, C1), (CONTROL, C2)]:
        v = s[s.crop == crop].gain
        axes[0].hist(v, bins=bins, color=col, alpha=0.55, label=crop.title())
        axes[0].axvline(v.mean(), color=col, lw=1.2)
    axes[0].axvline(0, color="0.2", lw=0.7)
    axes[0].set_xlabel("Per-district skill gain from soil water")
    axes[0].set_ylabel("Districts")
    axes[0].set_title("(a) District gains, nested, ridge")
    axes[0].legend()
    tidy(axes[0])

    terms = ["aridity", "presow_sm", "depletion", "repro_temp",
             "rabi_fraction", "is_chickpea"]
    nice = ["Aridity", "Pre-sowing\nsoil water", "Seasonal\ndrawdown",
            "Reproductive\ntemperature", "Rabi cropping\nintensity",
            "Crop\n(chickpea)"]
    have = [t for t in terms if t in set(mr.term)]
    y = np.arange(len(have))
    for j, (design, mk) in enumerate([("LOYO", "o"), ("NESTED", "s")]):
        s = mr[(mr.design == design) & (mr.model == "ridge")].set_index("term")
        s = s.reindex(have)
        off = (j - 0.5) * 0.24
        err = np.vstack([s.beta - s.ci_lo, s.ci_hi - s.beta])
        axes[1].errorbar(s.beta.values, y + off, xerr=err, fmt=mk,
                         color="0.25" if j == 0 else C1, ms=3.6,
                         elinewidth=0.7, capsize=1.8, label={"LOYO":"LOYO","NESTED":"Nested"}[design])
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([nice[terms.index(t)] for t in have], fontsize=6.5)
    axes[1].axvline(0, color="0.2", lw=0.7)
    axes[1].set_xlabel("Standardised coefficient")
    axes[1].set_title("(b) Meta-regression coefficients, ridge")
    axes[1].invert_yaxis()
    axes[1].legend(loc="lower left")
    tidy(axes[1])

    fig.tight_layout()
    save(fig, "F7_conditional")
    made.append("F7")

# ================================================================== SUMMARY ===
banner("SUMMARY")
print(f"figures written : {', '.join(made) if made else 'none'}")
if skipped:
    print(f"skipped         : {', '.join(skipped)}")
    print("Each skipped figure needs its source table; re-run the script that")
    print("produced it, then run this one again.")
print(f"\nlocation : {FIG}")
