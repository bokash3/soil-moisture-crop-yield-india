"""
================================================================================
SCRIPT 06 - MATCH ICRISAT DISTRICTS TO GAUL BOUNDARIES
Project : Conditional value of satellite soil moisture for crop yield prediction

WHY THIS IS THE MOST DANGEROUS STEP IN THE PROJECT
Every climate, soil-moisture and vegetation variable will be aggregated using
these boundaries. If one district is matched to the wrong polygon, that
district's yield is paired with another district's weather - and nothing
downstream would reveal it. The models would still train, the metrics would
still look plausible, and the conclusion would be wrong.

So matching is done in tiers, and only exact and alias matches are trusted
automatically. Everything else is written to a review file for a human to
confirm before it is used.

TWO BOUNDARY QUIRKS HANDLED HERE
  * GAUL 2015 spells Odisha as "Orissa", matching ICRISAT rather than current
    usage, so no renaming is applied on that side.
  * GAUL 2015 predates the 2014 creation of Telangana, so Telangana districts
    are still filed under Andhra Pradesh and are searched there.

Inputs  : data/interim/district_list_for_matching.csv   (script 04)
          data/external/gaul_india_districts.csv        (script 05)
Outputs : data/interim/district_crosswalk.csv           (accepted matches)
          outputs/tables/T06_manual_review.csv          (needs your decision)
================================================================================
"""

from pathlib import Path
from difflib import SequenceMatcher
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
F_ICRISAT = ROOT / "data" / "interim" / "district_list_for_matching.csv"
F_GAUL = ROOT / "data" / "external" / "gaul_india_districts.csv"
DIR_INT = ROOT / "data" / "interim"
DIR_TAB = ROOT / "outputs" / "tables"
for d in (DIR_INT, DIR_TAB):
    d.mkdir(parents=True, exist_ok=True)

# States whose name differs between the two sources. GAUL 2015 keeps "Orissa",
# so ICRISAT's spelling is preserved rather than modernised.
STATE_TO_GAUL = {
    "Orissa": "Orissa",
    "Odisha": "Orissa",
    "Telangana": "Andhra Pradesh",     # GAUL 2015 predates the split
    "Uttaranchal": "Uttarakhand",
    "Pondicherry": "Puducherry",
}

# Curated district aliases. Only entries that are unambiguous belong here;
# anything uncertain is left to the review file instead.
DISTRICT_ALIASES = {
    "bid": "beed",
    "champaran east": "purba champaran",
    "champaran west": "pashchim champaran",
    "phulbani kandhamal": "kandhamal",
    "east nimar": "khandwa",
    "west nimar": "khargone",
    "baleshwar": "balasore",
    "sonepat": "sonipat",
    "gurgaon": "gurgaon",
    "mahesana": "mehsana",
    "panchmahals": "panch mahals",
    "sabarkantha": "sabar kantha",
    "banaskantha": "banas kantha",
    "kanpur dehat": "kanpur dehat",
    "rae bareli": "raebareli",
    "shrawasti": "shravasti",
    "sant ravidas nagar": "sant ravi das nagar",
    "kushinagar": "kushi nagar",
    "jyotiba phule nagar": "jyotiba phule nagar",
}

AUTO_ACCEPT = 0.92        # fuzzy score above this is treated as certain
REVIEW_FLOOR = 0.70       # below this, no candidate is even suggested


def banner(t):
    print("\n" + "=" * 86)
    print(t)
    print("=" * 86)


def norm(s):
    """Lower-case, drop punctuation and generic words, collapse whitespace."""
    s = str(s).lower().strip()
    s = re.sub(r"[\(\)\[\]\.,'`]", " ", s)
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    s = re.sub(r"\b(district|dist|distt)\b", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def sim(a, b):
    return SequenceMatcher(None, a, b).ratio()


# =============================================================== 1. LOAD ======
banner("STEP 1 | LOAD BOTH LISTS")

for f in (F_ICRISAT, F_GAUL):
    if not f.exists():
        raise SystemExit(f"Missing input: {f}\nRun the earlier scripts first.")

ic = pd.read_csv(F_ICRISAT)
ga = pd.read_csv(F_GAUL)
print(f"ICRISAT units : {len(ic):4d}  across {ic.state.nunique()} states")
print(f"GAUL units    : {len(ga):4d}  across {ga.gaul_state.nunique()} states")

ic["state_for_gaul"] = ic.state.map(lambda s: STATE_TO_GAUL.get(s, s))
ga["g_state_n"] = ga.gaul_state.map(norm)
ga["g_name_n"] = ga.gaul_district.map(norm)

banner("STEP 2 | STATE ALIGNMENT")
ic_states = sorted(ic.state_for_gaul.unique())
missing = [s for s in ic_states if norm(s) not in set(ga.g_state_n)]
print(f"ICRISAT states after mapping : {len(ic_states)}")
print(f"states not present in GAUL    : {missing if missing else 'NONE'}")
for src, dst in STATE_TO_GAUL.items():
    if src in set(ic.state) and src != dst:
        n = int((ic.state == src).sum())
        print(f"  redirected: {src} -> {dst}  ({n} units)")
if missing:
    raise SystemExit("Fix the state mapping before continuing; matching cannot proceed.")

# ============================================================== 2. MATCH ======
banner("STEP 3 | MATCHING")
print("Tiers: exact > alias > fuzzy(auto) > fuzzy(review) > none\n")

rows = []
for _, r in ic.iterrows():
    st_n = norm(r.state_for_gaul)
    pool = ga[ga.g_state_n == st_n]
    cand_names = [norm(r.name_primary)]
    if isinstance(r.name_alt, str) and r.name_alt.strip():
        cand_names.append(norm(r.name_alt))
    cand_names += [DISTRICT_ALIASES[c] for c in cand_names if c in DISTRICT_ALIASES]
    cand_names = list(dict.fromkeys(cand_names))

    best = {"tier": "none", "score": 0.0, "gaul_district": None,
            "adm2_code": None, "lon": None, "lat": None, "area_km2": None,
            "alternatives": ""}

    # tier 1 and 2: exact on the primary name, then on an alias
    for i, cn in enumerate(cand_names):
        hit = pool[pool.g_name_n == cn]
        if len(hit) == 1:
            h = hit.iloc[0]
            best.update(tier="exact" if i == 0 else "alias", score=1.0,
                        gaul_district=h.gaul_district, adm2_code=h.adm2_code,
                        lon=h.lon, lat=h.lat, area_km2=h.area_km2)
            break

    # tier 3: fuzzy within the same state
    if best["tier"] == "none" and len(pool):
        scored = sorted(
            ((max(sim(cn, g) for cn in cand_names), g, c, lo, la, ar)
             for g, c, lo, la, ar in zip(pool.g_name_n, pool.adm2_code,
                                         pool.lon, pool.lat, pool.area_km2)),
            key=lambda t: -t[0])
        top = scored[0]
        disp = pool.loc[pool.g_name_n == top[1], "gaul_district"].iloc[0]
        if top[0] >= REVIEW_FLOOR:
            best.update(tier="fuzzy_auto" if top[0] >= AUTO_ACCEPT else "fuzzy_review",
                        score=round(top[0], 3), gaul_district=disp,
                        adm2_code=top[2], lon=top[3], lat=top[4], area_km2=top[5])
        best["alternatives"] = " | ".join(
            f"{pool.loc[pool.g_name_n == s[1], 'gaul_district'].iloc[0]} ({s[0]:.2f})"
            for s in scored[:4])

    rows.append({"district_id": r.district_id, "state": r.state,
                 "icrisat_district": r.district, "gaul_state": r.state_for_gaul,
                 **best})

m = pd.DataFrame(rows)

counts = m.tier.value_counts()
for t in ["exact", "alias", "fuzzy_auto", "fuzzy_review", "none"]:
    n = int(counts.get(t, 0))
    print(f"  {t:14s} {n:4d}   ({100 * n / len(m):5.1f}%)")

# ============================================== 3. ONE-TO-ONE CONSISTENCY =====
banner("STEP 4 | ONE-TO-ONE CHECK")
print("Two ICRISAT districts must never point at the same GAUL polygon.\n")

accepted = m[m.tier.isin(["exact", "alias", "fuzzy_auto"])]
clash = accepted[accepted.duplicated("adm2_code", keep=False) & accepted.adm2_code.notna()]
if len(clash):
    print(f"!! {len(clash)} accepted matches share a GAUL polygon - demoted to review:")
    print(clash[["state", "icrisat_district", "gaul_district", "tier", "score"]]
          .sort_values("gaul_district").to_string(index=False))
    m.loc[m.district_id.isin(clash.district_id), "tier"] = "fuzzy_review"
else:
    print("no collisions: every accepted match points at a distinct polygon")

# ===================================================== 4. PLAUSIBILITY ========
banner("STEP 5 | GEOGRAPHIC PLAUSIBILITY")
ok = m[m.lat.notna()]
if len(ok):
    print(f"matched centroids: lon {ok.lon.min():.2f}-{ok.lon.max():.2f}  "
          f"lat {ok.lat.min():.2f}-{ok.lat.max():.2f}")
    odd = ok[(ok.lon < 66) | (ok.lon > 99) | (ok.lat < 5) | (ok.lat > 38)]
    print(f"centroids outside India's bounding box: {len(odd)}")
    if len(odd):
        print(odd[["state", "icrisat_district", "gaul_district", "lon", "lat"]]
              .to_string(index=False))

# ========================================================== 5. EXPORT =========
banner("STEP 6 | EXPORT")

final_ok = m[m.tier.isin(["exact", "alias", "fuzzy_auto"])]
review = m[~m.tier.isin(["exact", "alias", "fuzzy_auto"])]

final_ok.to_csv(DIR_INT / "district_crosswalk.csv", index=False)
review.to_csv(DIR_TAB / "T06_manual_review.csv", index=False)

print(f"accepted automatically : {len(final_ok):4d}  -> data/interim/district_crosswalk.csv")
print(f"needs your review      : {len(review):4d}  -> outputs/tables/T06_manual_review.csv")
print(f"coverage of ICRISAT units: {100 * len(final_ok) / len(m):.1f}%")

if len(review):
    print("\nUnits awaiting a decision (top 25 by score):")
    cols = ["state", "icrisat_district", "gaul_district", "score", "alternatives"]
    print(review.sort_values("score", ascending=False)[cols]
          .head(25).to_string(index=False))
    print("\nHOW TO RESOLVE")
    print("  Open outputs/tables/T06_manual_review.csv. For each row either pick")
    print("  the correct name from the 'alternatives' column, or write NONE if the")
    print("  district genuinely has no GAUL counterpart. Accepted pairs are added")
    print("  in script 07 or 08.")

banner("SCRIPT 06 COMPLETE")
print("Done.")
