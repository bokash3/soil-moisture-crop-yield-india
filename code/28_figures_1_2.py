"""
================================================================================
SCRIPT 28 - FIGURES 1 AND 2
Project : Conditional value of soil water for crop yield anomaly prediction

The only two figures in the plan that do not yet exist. Everything else is a
redraw of an analysis already run.

F1  STUDY AREA
    Three panels: chickpea area, wheat area, and aridity, over the 129 paired
    districts. District polygons are pulled from Earth Engine and drawn
    directly; if Earth Engine is unavailable the script falls back to centroids
    scaled by district area, which is less elegant but still honest.

    The panel that matters is the third. The reader needs to see at a glance
    that every district in the sample is arid or semi-arid, because that is the
    reason the conditional hypotheses on aridity could not be resolved. A map
    that shows the limitation is more use than one that hides it.

F2  ANALYTICAL FRAMEWORK
    A schematic, not a plot. It has to carry four things in one view: that both
    crops share districts and season, that feature blocks are added in both
    orderings, that three validation designs are compared, and where each
    hypothesis is tested. This is the figure that decides whether a reader
    continues past page two, so it is drawn deliberately rather than generated.

Inputs  : data/interim/district_crosswalk_final.csv
          data/processed/analysis_dataset_rabi.csv
Outputs : outputs/figures/F1_study_area.png / .pdf
          outputs/figures/F2_framework.png / .pdf
================================================================================
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch
from matplotlib.collections import PatchCollection

ROOT = Path(__file__).resolve().parents[1]
F_CROSS = ROOT / "data" / "interim" / "district_crosswalk_final.csv"
F_DATA = ROOT / "data" / "processed" / "analysis_dataset_rabi.csv"
DIR_FIG = ROOT / "outputs" / "figures"
DIR_INT = ROOT / "data" / "interim"
DIR_FIG.mkdir(parents=True, exist_ok=True)

PRIMARY, CONTROL = "CHICKPEA", "WHEAT"
GEOJSON_CACHE = DIR_INT / "district_polygons.json"

# Publication styling, applied once.
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 8,
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "axes.linewidth": 0.6,
    "savefig.dpi": 400,
    "savefig.bbox": "tight",
})


def banner(t):
    print("\n" + "=" * 84)
    print(t)
    print("=" * 84)


# =============================================================== 1. DATA ======
banner("STEP 1 | LOAD")
for f in (F_CROSS, F_DATA):
    if not f.exists():
        raise SystemExit(f"Missing {f}. Run the earlier scripts first.")

cross = pd.read_csv(F_CROSS)
data = pd.read_csv(F_DATA)

dist = (data.groupby(["district_id", "state"])
        .agg(precip=("season_precip_mm", "mean"),
             pet=("season_pet_mm", "mean"))
        .reset_index())
dist["aridity"] = dist.precip / dist.pet.replace(0, np.nan)

area = (data.pivot_table(index="district_id", columns="crop",
                         values="area_1000ha", aggfunc="mean").reset_index())
dist = dist.merge(area, on="district_id", how="left")
dist = dist.merge(cross[["district_id", "adm2_code", "lon", "lat"]],
                  on="district_id", how="left")

print(f"districts in the figure : {len(dist)}")
print(f"states                  : {dist.state.nunique()}")
print(f"aridity range           : {dist.aridity.min():.3f} .. {dist.aridity.max():.3f}")
for c in (PRIMARY, CONTROL):
    if c in dist.columns:
        print(f"{c:9s} area (1000 ha)  : {dist[c].min():.1f} .. {dist[c].max():.1f}")

# ==================================================== 2. DISTRICT POLYGONS ====
banner("STEP 2 | DISTRICT GEOMETRY")

polys = None
if GEOJSON_CACHE.exists():
    import json
    polys = json.loads(GEOJSON_CACHE.read_text(encoding="utf-8"))
    print(f"loaded {len(polys)} cached polygons")
else:
    try:
        import ee
        import json
        pf = ROOT / ".ee_project"
        pid = pf.read_text(encoding="utf-8").strip() if pf.exists() else ""
        ee.Initialize(project=pid) if pid else ee.Initialize()

        def rings_of(geom):
            """Extract outer rings from any GeoJSON geometry type.

            Earth Engine returns Polygon, MultiPolygon or occasionally a
            GeometryCollection depending on how simplification resolves an
            island or a sliver, so each case is handled rather than assumed.
            """
            if not geom:
                return []
            t = geom.get("type")
            if t == "Polygon":
                co = geom.get("coordinates") or []
                return [r for r in co[:1] if r]
            if t == "MultiPolygon":
                co = geom.get("coordinates") or []
                return [p[0] for p in co if p and p[0]]
            if t == "GeometryCollection":
                out = []
                for g in geom.get("geometries", []):
                    out.extend(rings_of(g))
                return out
            return []

        codes = sorted(int(c) for c in dist.adm2_code.dropna().unique())
        base = (ee.FeatureCollection("FAO/GAUL_SIMPLIFIED_500m/2015/level2")
                .filter(ee.Filter.inList("ADM2_CODE", codes)))

        polys, skipped = {}, 0
        # Fetched in chunks: one oversized request can fail on payload alone.
        chunks = [codes[i:i + 40] for i in range(0, len(codes), 40)]
        for k, ch in enumerate(chunks, 1):
            sub = base.filter(ee.Filter.inList("ADM2_CODE", ch))
            sub = sub.map(lambda f: ee.Feature(
                f.geometry().simplify(maxError=3000),
                {"ADM2_CODE": f.get("ADM2_CODE")}))
            feats = sub.getInfo().get("features", [])
            for f in feats:
                code = (f.get("properties") or {}).get("ADM2_CODE")
                rings = rings_of(f.get("geometry"))
                if code is None or not rings:
                    skipped += 1
                    continue
                polys[str(code)] = rings
            print(f"  chunk {k}/{len(chunks)}: {len(polys)} polygons so far")

        if polys:
            GEOJSON_CACHE.write_text(json.dumps(polys), encoding="utf-8")
            print(f"fetched and cached {len(polys)} polygons"
                  f"{f', skipped {skipped}' if skipped else ''}")
        else:
            polys = None
            print("no usable geometry returned; using centroids")
    except Exception as e:
        print(f"polygons unavailable ({type(e).__name__}: {str(e)[:80]})")
        print("falling back to centroids scaled by district area")
        polys = None

# ============================================================== 3. FIGURE 1 ===
banner("STEP 3 | FIGURE 1 - STUDY AREA")

panels = [
    (PRIMARY, "Chickpea area (1000 ha)", "YlGn"),
    (CONTROL, "Wheat area (1000 ha)", "YlOrBr"),
    ("aridity", "P/PET, September–April", "RdYlBu"),
]

fig, axes = plt.subplots(1, 3, figsize=(7.6, 2.9))
for ax, (col, title, cmap) in zip(axes, panels):
    if col not in dist.columns:
        ax.set_visible(False)
        continue
    vals = dist[col].astype(float)
    vmin, vmax = np.nanpercentile(vals, [2, 98])
    norm = plt.Normalize(vmin, vmax)
    cm = plt.get_cmap(cmap)

    if polys:
        patches, colors = [], []
        for _, r in dist.iterrows():
            key = str(int(r.adm2_code)) if pd.notna(r.adm2_code) else None
            if key not in polys or pd.isna(r[col]):
                continue
            for ring in polys[key]:
                patches.append(Polygon(np.array(ring), closed=True))
                colors.append(r[col])
        pc = PatchCollection(patches, cmap=cm, norm=norm,
                             edgecolor="white", linewidths=0.25)
        pc.set_array(np.array(colors))
        ax.add_collection(pc)
        ax.autoscale_view()
    else:
        s = 18 + 120 * (vals - vals.min()) / (vals.max() - vals.min() + 1e-9)
        ax.scatter(dist.lon, dist.lat, c=vals, s=s, cmap=cm, norm=norm,
                   edgecolor="0.3", linewidth=0.3)

    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xlabel("Longitude (°E)")
    if ax is axes[0]:
        ax.set_ylabel("Latitude (°N)")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cm), ax=ax,
                      fraction=0.042, pad=0.03, extend="both")
    cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(labelsize=6)

# The aridity ceiling is read from the data rather than asserted, because it
# is the number that bounds what the conditional analysis could resolve.
a_max = float(dist.aridity.max())

fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(DIR_FIG / f"F1_study_area.{ext}")
plt.close(fig)
print(f"written : {DIR_FIG / 'F1_study_area.png'} (+ .pdf)")

# ============================================================== 4. FIGURE 2 ===
banner("STEP 4 | FIGURE 2 - ANALYTICAL FRAMEWORK")

fig, ax = plt.subplots(figsize=(8.2, 5.6))
ax.set_xlim(0, 100)
ax.set_ylim(2, 101)
ax.axis("off")

C_CROP1, C_CROP2 = "#2166ac", "#b2182b"
C_BLOCK, C_TEST, C_NOTE = "#e8eef4", "#fdf0e3", "#f5f5f5"


def box(x, y, w, h, text, fc, ec="0.4", fs=7, weight="normal", ha="center"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4",
                                fc=fc, ec=ec, lw=0.7))
    ax.text(x + w / 2 if ha == "center" else x + 1.5, y + h / 2, text,
            ha=ha, va="center", fontsize=fs, fontweight=weight, wrap=True)


def arrow(x1, y1, x2, y2, color="0.35", style="-|>", lw=0.9, ls="-"):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle=style,
                                 mutation_scale=9, color=color, lw=lw,
                                 linestyle=ls, shrinkA=2, shrinkB=2))


# --- the shared setting -----------------------------------------------------
box(14, 91, 72, 7,
    "129 districts  ·  10 states  ·  same rabi season  ·  identical processing",
    C_NOTE, fs=8, weight="bold")

box(7, 79, 40, 8,
    f"{PRIMARY.title()}\ngrown largely on water stored before sowing",
    "#dce9f5", ec=C_CROP1)
box(53, 79, 40, 8,
    f"{CONTROL.title()}\npredominantly irrigated during the season",
    "#f6dedc", ec=C_CROP2)
arrow(38, 90.6, 30, 87.6)
arrow(62, 90.6, 70, 87.6)

# --- feature blocks, both orderings ----------------------------------------
ax.text(50, 73, "Feature blocks, added in BOTH orderings",
        ha="center", fontsize=8, fontweight="bold")

blocks = ["Climate", "+ Atmospheric\ndemand", "+ Canopy state\n(rabi-masked VI)",
          "+ Soil water"]
xs = [6, 29, 52, 75]
for x, b in zip(xs, blocks):
    box(x, 62, 19, 8, b, C_BLOCK)
for i in range(3):
    arrow(xs[i] + 19, 66, xs[i + 1], 66)

box(52, 49, 19, 7, "+ Soil water", C_BLOCK)
box(75, 49, 19, 7, "+ Canopy state", C_BLOCK)
arrow(44, 61.4, 52, 53.5, ls="--")
arrow(71, 52.5, 75, 52.5)
ax.text(25, 57.5, "forward ordering: canopy first, soil water second",
        ha="center", fontsize=6.5, style="italic", color="0.45")
ax.text(25, 52.5, "reverse ordering: soil water first, canopy second",
        ha="center", fontsize=6.5, style="italic", color="0.45")

# --- validation -------------------------------------------------------------
ax.text(50, 41.5, "Validation designs, folds identical across blocks",
        ha="center", fontsize=8, fontweight="bold")
vd = [("Random\n5-fold", "leaks space and time"),
      ("Leave-one-\nyear-out", "a new season,\nknown districts"),
      ("Leave-one-\nstate-out", "a new region,\nknown seasons"),
      ("Nested\nspace × time", "a new season,\nunseen region")]
for i, (name, note) in enumerate(vd):
    x = 3 + i * 24
    box(x, 31, 22, 7.5, name, C_NOTE, fs=7)
    ax.text(x + 11, 29.5, note, ha="center", va="top", fontsize=6, color="0.35")

# --- what is tested ---------------------------------------------------------
ax.text(50, 21.5, "What each contrast tests", ha="center", fontsize=8,
        fontweight="bold")

tests = [
    ("H1", "soil water beyond climate\nand demand", 3),
    ("H2", "larger gain for the\nstored-moisture crop", 27),
    ("redundancy", "how much the canopy\nalready carries", 51),
    ("skill audit", "how much apparent skill\nis design, not signal", 75),
]
for tag, desc, x in tests:
    box(x, 9, 22, 9, f"{tag}\n{desc}", C_TEST, fs=6.5)

# --- inference footnote -----------------------------------------------------
ax.text(50, 4,
        "Inference: bootstrap resampling DISTRICTS, not rows  ·  "
        "two model families reported throughout  ·  "
        "crop effect additionally permutation-tested",
        ha="center", fontsize=6.5, color="0.3")

for ext in ("png", "pdf"):
    fig.savefig(DIR_FIG / f"F2_framework.{ext}")
plt.close(fig)
print(f"written : {DIR_FIG / 'F2_framework.png'} (+ .pdf)")

banner("SCRIPT 28 COMPLETE")
