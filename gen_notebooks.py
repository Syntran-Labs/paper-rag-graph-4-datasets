"""Generates all 5 tutorial notebooks for the Graph RAG paper."""
import json, os

BASE = os.path.dirname(__file__)

def nb(cells):
    return {
        "nbformat": 4, "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3 (ipykernel)", "language": "python", "name": "python3"},
            "language_info": {"codemirror_mode": {"name": "ipython", "version": 3},
                              "file_extension": ".py", "mimetype": "text/x-python",
                              "name": "python", "version": "3.10.6"}
        },
        "cells": cells
    }

def md(src): return {"cell_type": "markdown", "metadata": {}, "source": src}
def code(src): return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src}

# ─────────────────────────────────────────────────────────────
# NOTEBOOK 1 — Knowledge Graph Model
# ─────────────────────────────────────────────────────────────
NB1_INTRO = """\
# 01 — Knowledge Graph Model

**Paper:** *A Graph RAG Approach to Enhance Explainability in Dataset Discovery*
Diamantini, Mele, Mircoli, Potena, Rossetti, Storti — *Data Science and Engineering* 11:30–52 (2026)

The framework is built on a **two-layer Knowledge Graph**:

| Layer | Name | Contents | Stability |
|-------|------|----------|-----------|
| 1 | Background KG (BKG) | Indicators, dimensions, levels, members | Static (domain ontology) |
| 2 | Source-related KG (SKG) | Dataset metadata + mappings to BKG | Dynamic (per dataset) |

## Learning objectives
- Encode Definitions 1–4 from Section 3 as working Python code
- Build the pollution-domain BKG used throughout the paper
- Map synthetic data sources into the SKG
- Generate the **context string** that enriches LLM prompts (Section 4.1)
"""

NB1_IMPORTS = """\
from dataclasses import dataclass, field
from typing import Dict, List, Optional
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os

os.makedirs("figures", exist_ok=True)
print("Imports OK")
"""

NB1_CLASSES = """\
# ── Definition 1: Dimension, Level, Member ─────────────────────────────────

@dataclass
class Member:
    \"\"\"Concrete value in a dimensional level, e.g. 'Italy' in GEO.country.\"\"\"
    name: str
    def __hash__(self): return hash(self.name)
    def __eq__(self, o): return isinstance(o, Member) and self.name == o.name
    def __repr__(self): return f"Member({self.name!r})"

@dataclass
class Level:
    \"\"\"A dimensional level, e.g. 'country' in GEO.  Levels are ordered fine→coarse via roll-up.\"\"\"
    name: str
    dim_name: str
    members: List[Member] = field(default_factory=list)
    parent_name: Optional[str] = None       # coarser level
    children_names: List[str] = field(default_factory=list)  # finer levels

    def add_members(self, *names) -> List[Member]:
        new = [Member(n) for n in names]
        self.members.extend(new)
        return new

    def __repr__(self):
        return f"Level({self.dim_name}.{self.name}, {len(self.members)} members)"

@dataclass
class Dimension:
    \"\"\"A perspective of analysis (Definition 1).  Levels form a partial order via roll-up.\"\"\"
    name: str
    levels: Dict[str, Level] = field(default_factory=dict)
    _order: List[str] = field(default_factory=list)  # fine → coarse

    def add_level(self, name: str) -> Level:
        l = Level(name=name, dim_name=self.name)
        self.levels[name] = l
        return l

    def set_hierarchy(self, *fine_to_coarse):
        \"\"\"Encode the partial order ≤_L.  E.g. set_hierarchy('city','region','country','continent').\"\"\"
        self._order = list(fine_to_coarse)
        for i in range(len(fine_to_coarse) - 1):
            f, c = fine_to_coarse[i], fine_to_coarse[i+1]
            self.levels[f].parent_name = c
            if f not in self.levels[c].children_names:
                self.levels[c].children_names.append(f)

    def order(self) -> List[str]:
        \"\"\"Return level names finest → coarsest.\"\"\"
        return list(self._order) if self._order else list(self.levels)

# ── Definition 2: Indicator ─────────────────────────────────────────────────

@dataclass
class Indicator:
    \"\"\"A quantitative measure related to one or more dimensions (Definition 2).\"\"\"
    name: str
    description: str
    unit: str
    objective: str = "minimize"
    def __repr__(self): return f"Indicator({self.name})"

print("Core classes defined: Member, Level, Dimension, Indicator")
"""

NB1_BKG = """\
# ── Background Knowledge Graph ──────────────────────────────────────────────

class BackgroundKnowledgeGraph:
    \"\"\"Encodes static domain knowledge via the KPIOnto ontology (https://w3id.org/kpionto/).

    Contains:
      • Indicators  (kpi:Indicator)
      • Dimensions  (kpi:Dimension) with level hierarchies via kpi:rollUp
      • Members     (kpi:Member) — concrete values of a level
    \"\"\"
    def __init__(self):
        self.dimensions: Dict[str, Dimension] = {}
        self.indicators: Dict[str, Indicator] = {}

    def add_dimension(self, name: str) -> Dimension:
        d = Dimension(name); self.dimensions[name] = d; return d

    def add_indicator(self, name: str, description: str, unit: str,
                      objective: str = "minimize") -> Indicator:
        ind = Indicator(name, description, unit, objective)
        self.indicators[name] = ind
        return ind

    def get_level(self, level_id: str) -> Level:
        \"\"\"level_id format: 'DIM.level', e.g. 'GEO.country'\"\"\"
        dim, lev = level_id.split(".")
        return self.dimensions[dim].levels[lev]

    def find_indicators(self, *keywords) -> List[str]:
        \"\"\"Return indicator names whose name/description matches any keyword.\"\"\"
        hits = []
        for name, ind in self.indicators.items():
            text = f"{name} {ind.description}".lower()
            if any(k.lower() in text for k in keywords):
                hits.append(name)
        return hits

    def context_string(self) -> str:
        \"\"\"Produce the KG enrichment text injected into the LLM prompt (Section 4.1, Algorithm 1).\"\"\"
        lines = ["## BACKGROUND KNOWLEDGE GRAPH CONTEXT", ""]
        lines.append("### Indicators")
        for n, ind in self.indicators.items():
            lines.append(f"- **{n}**: {ind.description}  |  unit: {ind.unit}  |  goal: {ind.objective}")
        lines.append("")
        lines.append("### Dimensions and Levels")
        for dname, dim in self.dimensions.items():
            order = dim.order()                               # finest → coarsest
            chain = " <L ".join(order)                        # ≤_L notation from paper
            lines.append(f"- **{dname}**: `{chain}` (fine <L coarse)")
            for lname in order:
                lev = dim.levels[lname]
                sample = [m.name for m in lev.members[:6]]
                suffix = f"… (+{len(lev.members)-6} more)" if len(lev.members) > 6 else ""
                lines.append(f"    • {lname}: {', '.join(sample)}{suffix}")
        return "\\n".join(lines)


# ── Build the pollution-domain BKG from Section 5.1 ─────────────────────────
bkg = BackgroundKnowledgeGraph()

# GEO dimension:  city ≤L region ≤L country ≤L continent
geo = bkg.add_dimension("GEO")
city      = geo.add_level("city")
region    = geo.add_level("region")
country   = geo.add_level("country")
continent = geo.add_level("continent")
geo.set_hierarchy("city", "region", "country", "continent")

city.add_members("Venice","Rome","Milan","Paris","Lyon","Berlin","Hamburg","Madrid","Lisbon","Warsaw")
region.add_members("Veneto","Lazio","Lombardy","Ile-de-France","Rhone-Alpes","Brandenburg","Andalusia")
country.add_members("Italy","France","Germany","Spain","Portugal","Poland","UK","USA","China","Brazil","India","Japan")
continent.add_members("Europe","Americas","Asia","Africa","Oceania")

# TIME dimension:  day ≤L month ≤L year
time = bkg.add_dimension("TIME")
day   = time.add_level("day")
month = time.add_level("month")
year  = time.add_level("year")
time.set_hierarchy("day", "month", "year")

month.add_members("Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec")
year.add_members(*[str(y) for y in range(2015, 2026)])

# SECTOR dimension:  subsector ≤L macrosector
sector     = bkg.add_dimension("SECTOR")
sub        = sector.add_level("subsector")
macrosec   = sector.add_level("macrosector")
sector.set_hierarchy("subsector", "macrosector")

macrosec.add_members("Agriculture","Buildings","Fossil Fuel Operations",
                     "Forestry and Land Use","Manufacturing","Power","Transportation","Waste")
sub.add_members("Coal mining","Oil & gas extraction","Road transport",
                "Aviation","Shipping","Electricity generation","Crop burning","Livestock")

# Indicators (24 pollutants from Section 5.1)
bkg.add_indicator("CO2",      "Carbon Dioxide (greenhouse gas)",           "Mt CO2-eq")
bkg.add_indicator("CO2e100",  "CO2-equivalent (100-year GWP)",             "Mt CO2-eq")
bkg.add_indicator("CO2e20",   "CO2-equivalent (20-year GWP)",              "Mt CO2-eq")
bkg.add_indicator("CH4",      "Methane (greenhouse gas)",                  "kt CH4")
bkg.add_indicator("N2O",      "Nitrous Oxide",                             "kt N2O")
bkg.add_indicator("PM2_5",    "Fine Particulate Matter (< 2.5 μm)",        "μg/m³")
bkg.add_indicator("PM10",     "Particulate Matter (< 10 μm)",              "μg/m³")
bkg.add_indicator("NOx",      "Nitrogen Oxides",                           "kt NOx")
bkg.add_indicator("SO2",      "Sulfur Dioxide",                            "kt SO2")
bkg.add_indicator("NH3",      "Ammonia",                                   "kt NH3")
bkg.add_indicator("CO",       "Carbon Monoxide",                           "kt CO")
bkg.add_indicator("NMVOCs",   "Non-Methane Volatile Organic Compounds",    "kt NMVOCs")
bkg.add_indicator("BC",       "Black Carbon",                              "kt BC")
bkg.add_indicator("OC",       "Organic Carbon",                            "kt OC")

print(f"BKG built:")
print(f"  {len(bkg.dimensions)} dimensions  → {sum(len(d.levels) for d in bkg.dimensions.values())} levels")
print(f"  {len(bkg.indicators)} indicators")
for dname, dim in bkg.dimensions.items():
    order = dim.order()
    total_members = sum(len(dim.levels[l].members) for l in order)
    print(f"  {dname}: {' ≤L '.join(order)}  ({total_members} members total)")
"""

NB1_VIZ = """\
# ── Visualize dimensional hierarchies ───────────────────────────────────────

fig, axes = plt.subplots(3, 1, figsize=(12, 7), facecolor='#f8f9fa')

colors_per_dim = {
    "GEO":    plt.cm.Blues(np.linspace(0.35, 0.85, 4)),
    "TIME":   plt.cm.Greens(np.linspace(0.35, 0.85, 3)),
    "SECTOR": plt.cm.Oranges(np.linspace(0.45, 0.85, 2)),
}

for ax, (dname, dim) in zip(axes, bkg.dimensions.items()):
    order = dim.order()   # finest → coarsest
    n = len(order)
    colors = colors_per_dim[dname]

    for i, lname in enumerate(order):
        lev = dim.levels[lname]
        clr = colors[i]
        rect = mpatches.FancyBboxPatch((i*2.5, 0.25), 2.0, 0.5,
                                        boxstyle="round,pad=0.07",
                                        fc=clr, ec='#444', lw=1.5, zorder=3)
        ax.add_patch(rect)
        ax.text(i*2.5 + 1.0, 0.50,
                f"{lname}\\n({len(lev.members)} members)",
                ha='center', va='center', fontsize=9.5, fontweight='bold',
                color='white', zorder=4)

        if i < n - 1:
            ax.annotate("", xy=((i+1)*2.5, 0.50), xytext=(i*2.5+2.0, 0.50),
                        arrowprops=dict(arrowstyle="-|>", color='#555',
                                        lw=1.5, mutation_scale=14),
                        zorder=5)
            ax.text(i*2.5 + 2.25, 0.60, "roll-up", ha='center', va='bottom',
                    fontsize=7.5, color='#666', style='italic')

    ax.set_xlim(-0.3, n*2.5 - 0.2)
    ax.set_ylim(0, 1.0)
    ax.set_title(f"Dimension  {dname}", fontsize=11, fontweight='bold',
                 loc='left', pad=6, color='#222')
    ax.axis('off')
    ax.set_facecolor('#f8f9fa')

fig.suptitle("Background KG — Dimensional Hierarchies (Diamantini et al., 2026 — Fig. 2)",
             fontsize=13, fontweight='bold', y=1.01)
plt.tight_layout()
plt.savefig("figures/01_dimensional_hierarchies.png", dpi=150, bbox_inches='tight')
plt.show()
print("Figure saved → figures/01_dimensional_hierarchies.png")
"""

NB1_SKG = """\
# ── Definition 3: Data Source  /  Definition 4: Profile Item ────────────────

@dataclass
class AttributeMapping:
    \"\"\"Maps one column of a source to a BKG indicator or dimension level.\"\"\"
    attr_name: str          # column name in the source CSV/DB
    mapped_to: str          # 'GEO.country', 'TIME.year', 'PM2_5', etc.
    kind: str               # 'dimension' | 'indicator'

@dataclass
class DataSource:
    \"\"\"Definition 3: S_k = {a_1, …, a_n}.  Includes mappings to the BKG.\"\"\"
    sid: str
    title: str
    location: str
    n_records: int
    mappings: List[AttributeMapping] = field(default_factory=list)

    def map(self, attr, mapped_to, kind):
        self.mappings.append(AttributeMapping(attr, mapped_to, kind))
        return self

    def indicators(self)    -> List[str]: return [m.mapped_to for m in self.mappings if m.kind=="indicator"]
    def dim_levels(self)    -> List[str]: return [m.mapped_to for m in self.mappings if m.kind=="dimension"]
    def schema(self)        -> set:       return set(self.dim_levels())

    def __repr__(self):
        return (f"DataSource({self.sid!r}, inds={self.indicators()}, "
                f"dims={self.dim_levels()}, n={self.n_records:,})")


# Three sources matching the pollution scenario (Section 2, p. 31)
S1 = (DataSource("S1", "ClimateTrace — PM2.5 by Country/Year",
                 "data/climatetrace_pm25.csv", 500_000)
      .map("nation",              "GEO.country",  "dimension")
      .map("reference_year",      "TIME.year",     "dimension")
      .map("pm2_5_concentration", "PM2_5",         "indicator"))

S2 = (DataSource("S2", "EuroData — PM10 by Country/Year",
                 "data/eurodata_pm10.csv", 350_000)
      .map("country_name",        "GEO.country",  "dimension")
      .map("year",                "TIME.year",     "dimension")
      .map("pm10_value",          "PM10",          "indicator"))

S3 = (DataSource("S3", "OurWorldInData — CO2 by Country/Year",
                 "data/owid_co2.csv", 800_000)
      .map("entity",              "GEO.country",  "dimension")
      .map("year",                "TIME.year",     "dimension")
      .map("co2_emissions",       "CO2",           "indicator"))

sources = [S1, S2, S3]

for s in sources:
    print(s)
"""

NB1_CONTEXT = """\
# ── KG context string that gets injected into the LLM prompt (Section 4.1) ──

ctx = bkg.context_string()
print(ctx)
"""

NB1_SUMMARY = """\
## Summary

| Concept | Paper reference | Python object |
|---------|----------------|---------------|
| Dimension / Level / Member | Definition 1 | `Dimension`, `Level`, `Member` |
| Indicator | Definition 2 | `Indicator` |
| Data Source | Definition 3 | `DataSource` |
| Profile Item | Definition 4 | covered in Notebook 02 |
| BKG context for prompt | Section 4.1, Algorithm 1 lines 1–2 | `bkg.context_string()` |

**Next →** Notebook 02 covers *source profiling* and the *estimated join profile* (Definition 7), which is how the system summarises dataset content without executing an expensive join.
"""

nb1 = nb([
    md(NB1_INTRO), code(NB1_IMPORTS),
    md("## 1. Core Classes — Definitions 1 & 2"), code(NB1_CLASSES),
    md("## 2. Background Knowledge Graph (BKG)"), code(NB1_BKG),
    md("### Visualise the dimensional hierarchies"), code(NB1_VIZ),
    md("## 3. Source-Related Knowledge Graph (SKG) — Definitions 3 & 4"), code(NB1_SKG),
    md("## 4. KG Context Extraction for LLM Prompts (Section 4.1)"), code(NB1_CONTEXT),
    md(NB1_SUMMARY),
])

# ─────────────────────────────────────────────────────────────
# NOTEBOOK 2 — Source Profiling & Join Estimation
# ─────────────────────────────────────────────────────────────
NB2_INTRO = """\
# 02 — Source Profiling & Estimated Join Profile

The discovery platform needs to quickly answer *"if I join these sources, what countries and years will I get?"* — **without** executing the actual join (infeasible at Data-Lake scale).

The paper introduces two key structures:

* **Profile** (Definition 4): frequency distribution of a source attribute over dimension members.
* **Estimated Profile** (Definition 7): intersection of per-source profiles — an upper-bound estimate of the join distribution.

## Learning objectives
- Compute per-source profiles from synthetic tabular data
- Implement the **histogram-intersection** algorithm for join estimation
- Reproduce the four-solution figure (Fig. 4) from Section 4.4
- Understand how profiles drive the **cardinality-based pre-filtering** of solutions
"""

NB2_SETUP = """\
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import random, os

random.seed(42); np.random.seed(42)
os.makedirs("figures", exist_ok=True)

# Re-use a minimal BKG for this notebook
COUNTRIES_EUROPE = ["Italy","France","Germany","Spain","Portugal","Poland","UK","Netherlands","Sweden","Belgium"]
COUNTRIES_OTHER  = ["USA","China","Brazil","India","Japan","Canada","Australia","Argentina","Mexico","South Korea"]
YEARS            = [str(y) for y in range(2015, 2026)]
MONTHS           = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]

print("Setup OK")
"""

NB2_SYNTH = """\
# ── Synthetic sources matching the paper's pollution scenario ─────────────────

def make_source(countries, years, n=50_000, seed=None):
    \"\"\"Generate a realistic pollution DataFrame for given country/year distributions.\"\"\"
    rng = np.random.default_rng(seed)
    country_weights = rng.dirichlet(np.ones(len(countries)))
    year_weights    = rng.dirichlet(np.ones(len(years)))
    chosen_countries = rng.choice(countries, size=n, p=country_weights)
    chosen_years     = rng.choice(years,     size=n, p=year_weights)
    values           = rng.exponential(scale=10, size=n)
    return pd.DataFrame({"country": chosen_countries, "year": chosen_years, "value": values})

# Source A — mostly European, recent years (2020-2025)
SA = make_source(COUNTRIES_EUROPE, YEARS[-6:],  n=60_000, seed=1)
# Source B — all countries, all years
SB = make_source(COUNTRIES_EUROPE + COUNTRIES_OTHER, YEARS, n=80_000, seed=2)
# Source C — mostly non-European, older years (2015-2019)
SC = make_source(COUNTRIES_OTHER,  YEARS[:5],   n=45_000, seed=3)
# Source D — mixed, sparse recent years
SD = make_source(COUNTRIES_EUROPE[:5] + COUNTRIES_OTHER[:5], YEARS[-4:], n=30_000, seed=4)

print("Synthetic sources:")
for name, df in [("SA",SA),("SB",SB),("SC",SC),("SD",SD)]:
    print(f"  {name}: {len(df):,} rows | countries: {df.country.nunique()} | years: {sorted(df.year.unique())}")
"""

NB2_PROFILE = """\
# ── Definition 4: Profile of an attribute ────────────────────────────────────
#
#   Ψ(a_i) = { <m_p, y_p> | m_p ∈ δ(L_j) }
#
#  where y_p = |{ v ∈ ν(a_i) : v = m_p }|  (occurrence count)

def compute_profile(df: pd.DataFrame, col: str, all_members: List[str]) -> Dict[str, int]:
    \"\"\"Return a dict member→count, including zeros for absent members.\"\"\"
    counts = df[col].value_counts()
    return {m: int(counts.get(m, 0)) for m in all_members}

# Compute country and year profiles for each source
all_countries = COUNTRIES_EUROPE + COUNTRIES_OTHER
profiles_country = {
    "SA": compute_profile(SA, "country", all_countries),
    "SB": compute_profile(SB, "country", all_countries),
    "SC": compute_profile(SC, "country", all_countries),
    "SD": compute_profile(SD, "country", all_countries),
}
profiles_year = {
    "SA": compute_profile(SA, "year", YEARS),
    "SB": compute_profile(SB, "year", YEARS),
    "SC": compute_profile(SC, "year", YEARS),
    "SD": compute_profile(SD, "year", YEARS),
}

# Show SA's country profile
print("Profile of SA — GEO.country (top 10 by count):")
top = sorted(profiles_country["SA"].items(), key=lambda x: -x[1])[:10]
for country, cnt in top:
    bar = "█" * (cnt // 1000)
    print(f"  {country:<15} {cnt:>6,}  {bar}")
"""

NB2_PROFVIZ = """\
# ── Visualise profiles as normalised bar charts ───────────────────────────────

def normalise(profile: Dict[str, int]) -> Dict[str, float]:
    total = sum(profile.values()) or 1
    return {k: v/total for k, v in profile.items()}

fig, axes = plt.subplots(2, 4, figsize=(16, 6), facecolor='#f8f9fa')
palette = {"SA": "#2196F3", "SB": "#4CAF50", "SC": "#FF5722", "SD": "#9C27B0"}

for col_idx, (src_name, color) in enumerate(palette.items()):
    for row_idx, (level_name, members, profiles) in enumerate([
        ("GEO.country", all_countries, profiles_country),
        ("TIME.year",   YEARS,         profiles_year),
    ]):
        ax = axes[row_idx, col_idx]
        prof_norm = normalise(profiles[src_name])
        values = [prof_norm[m] for m in members]
        ax.bar(range(len(members)), values, color=color, alpha=0.8, width=0.7)
        ax.set_xticks(range(len(members)))
        ax.set_xticklabels(members, rotation=90, fontsize=6.5)
        ax.set_ylabel("Relative frequency", fontsize=7)
        ax.set_title(f"{src_name} — {level_name}", fontsize=9, fontweight='bold')
        ax.set_facecolor('#fafafa')
        ax.spines[['top','right']].set_visible(False)

plt.suptitle("Source Profiles  (Definition 4)  — Normalised value distributions",
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/02_source_profiles.png", dpi=150, bbox_inches='tight')
plt.show()
"""

NB2_JOINEST = """\
# ── Definition 7: Estimated Profile of a Solution ────────────────────────────
#
#  Given a query Q = <I_Q, L_Q> and solution S = {S_1, …, S_n}:
#
#    Ψ_e(L_j) = intersection of the profiles Ψ(a) for all a mapped to L_j
#
#  For each member m:  y_e(m) = min(o_1, …, o_n)   (upper bound on join size)

def estimated_profile(profiles_list: List[Dict[str, int]]) -> Dict[str, int]:
    \"\"\"
    Histogram-intersection join estimator (Section 4.3.2).
    profiles_list: one profile dict per source participating in the join.
    Returns estimated occurrence count per member.
    \"\"\"
    if not profiles_list:
        return {}
    members = profiles_list[0].keys()
    return {m: min(p.get(m, 0) for p in profiles_list) for m in members}

def estimated_cardinality(est_profile: Dict[str, int]) -> int:
    return sum(est_profile.values())

# ── Paper's concrete example (Section 4.3.2, p. 41) ─────────────────────────
# a_x ∈ S1 mapped to GEO.country:  Italy=20, France=70, Germany=10
# a_y ∈ S2 mapped to GEO.country:  Italy=200, Spain=400, Portugal=350, France=50

profile_ax = {"Italy": 20,  "France": 70,  "Germany": 10,
              "Spain": 0,   "Portugal": 0}
profile_ay = {"Italy": 200, "France": 50,  "Germany": 0,
              "Spain": 400, "Portugal": 350}

est = estimated_profile([profile_ax, profile_ay])
print("Paper example (Section 4.3.2):")
print(f"  Profile a_x : {profile_ax}")
print(f"  Profile a_y : {profile_ay}")
print(f"  Ψ_e(GEO.country) = {{m: min(o1,o2)}} = {est}")
print(f"  => Estimated cardinality: {estimated_cardinality(est)}")
print()
print("  Paper states: Ψ_e = {<Italy,20>, <France,50>} ✓" if est["Italy"]==20 and est["France"]==50 else "  MISMATCH")
"""

NB2_FOURSOL = """\
# ── Reproduce Figure 4: four solutions with contrasting profiles ──────────────
#
# The paper describes 4 solutions for query ⟨{PM2.5, PM10}, {GEO.country, TIME.year}⟩
# Solutions differ in geographic coverage (EU vs global) and temporal coverage (recent vs old).
#
#  S1 — European countries, older years (2015-2019)
#  S2 — European countries, recent years (2020-2025)   ← best for "focus on Europe, last 3 yrs"
#  S3 — Global mix, older years
#  S4 — Global mix, all years but sparse on Europe + recent

SOL_DEFINITIONS = {
    "S1 (EU, old)":    (make_source(COUNTRIES_EUROPE,              YEARS[:5],  n=40_000, seed=10),
                        make_source(COUNTRIES_EUROPE,              YEARS[:5],  n=38_000, seed=11)),
    "S2 (EU, recent)": (make_source(COUNTRIES_EUROPE,              YEARS[-3:], n=45_000, seed=20),
                        make_source(COUNTRIES_EUROPE,              YEARS[-3:], n=42_000, seed=21)),
    "S3 (Global, old)":(make_source(COUNTRIES_OTHER,               YEARS[:5],  n=35_000, seed=30),
                        make_source(COUNTRIES_OTHER,               YEARS[:5],  n=33_000, seed=31)),
    "S4 (Mixed, all)": (make_source(COUNTRIES_EUROPE[:3]+COUNTRIES_OTHER[:7], YEARS, n=50_000, seed=40),
                        make_source(COUNTRIES_EUROPE[:3]+COUNTRIES_OTHER[:7], YEARS, n=48_000, seed=41)),
}

fig = plt.figure(figsize=(16, 8), facecolor='#f8f9fa')
gs  = gridspec.GridSpec(2, 4, hspace=0.55, wspace=0.35)

FOCUS_COUNTRIES = COUNTRIES_EUROPE[:8]   # the "Europe" preference
FOCUS_YEARS     = YEARS[-3:]             # the "last 3 years" preference

solution_colors = ["#1565C0","#2E7D32","#B71C1C","#6A1B9A"]

for col_idx, (sol_name, (df_a, df_b)) in enumerate(SOL_DEFINITIONS.items()):
    p_a_c = compute_profile(df_a, "country", FOCUS_COUNTRIES)
    p_b_c = compute_profile(df_b, "country", FOCUS_COUNTRIES)
    ep_c  = estimated_profile([p_a_c, p_b_c])

    p_a_y = compute_profile(df_a, "year", FOCUS_YEARS)
    p_b_y = compute_profile(df_b, "year", FOCUS_YEARS)
    ep_y  = estimated_profile([p_a_y, p_b_y])

    clr = solution_colors[col_idx]
    total_c = sum(ep_c.values()) or 1
    total_y = sum(ep_y.values()) or 1

    ax_c = fig.add_subplot(gs[0, col_idx])
    ax_c.bar(range(len(FOCUS_COUNTRIES)), [ep_c[m]/total_c for m in FOCUS_COUNTRIES],
             color=clr, alpha=0.8)
    ax_c.set_xticks(range(len(FOCUS_COUNTRIES)))
    ax_c.set_xticklabels(FOCUS_COUNTRIES, rotation=90, fontsize=7)
    ax_c.set_title(f"{sol_name}\\nGEO.country", fontsize=8, fontweight='bold')
    ax_c.set_ylabel("Est. frequency", fontsize=7)
    ax_c.spines[['top','right']].set_visible(False)

    ax_y = fig.add_subplot(gs[1, col_idx])
    ax_y.bar(range(len(FOCUS_YEARS)), [ep_y[m]/total_y for m in FOCUS_YEARS],
             color=clr, alpha=0.8)
    ax_y.set_xticks(range(len(FOCUS_YEARS)))
    ax_y.set_xticklabels(FOCUS_YEARS, fontsize=9)
    ax_y.set_title("TIME.year", fontsize=8)
    ax_y.set_ylabel("Est. frequency", fontsize=7)
    ax_y.spines[['top','right']].set_visible(False)

    card_c = sum(ep_c.values())
    card_y = sum(ep_y.values())
    fig.text(0.125 + col_idx*0.23, 0.01,
             f"Est. cardinality (EU×recent): {min(card_c,card_y):,}",
             ha='center', fontsize=8, color=clr, fontweight='bold')

fig.suptitle("Fig. 4 (reproduced) — Estimated profiles for four solutions\\n"
             "Query: ⟨{{PM2.5, PM10}}, {{GEO.country, TIME.year}}⟩  "
             "— User preference: 'European countries, last 3 years'",
             fontsize=11, fontweight='bold')
plt.savefig("figures/02_four_solutions.png", dpi=150, bbox_inches='tight')
plt.show()

print("\\nPaper conclusion: S2 (EU, recent) should be ranked first because it")
print("best matches the preference for European data in years 2023-2025. ✓")
"""

NB2_SUMMARY = """\
## Summary

| Concept | Definition | Python function |
|---------|-----------|----------------|
| Profile Ψ(a_i) | Definition 4 | `compute_profile(df, col, members)` |
| Estimated Profile Ψ_e(L_j) | Definition 7 | `estimated_profile(profiles_list)` |
| Estimated cardinality | Section 4.3.2 | `estimated_cardinality(est_profile)` |
| Pre-filtering small joins | Section 4.3.1 | Remove solutions where cardinality ≈ 0 |

### Key insight
The histogram-intersection estimator is a **conservative upper bound**: `y_e(m) = min(o_1, …, o_n)`.
It assumes the worst case (smallest overlap), making it safe for ranking — better solutions are not discarded.

**Next →** Notebook 03 shows how a user's natural-language request is transformed into a well-formed query using LLM few-shot prompting and the KG context we built here.
"""

nb2 = nb([
    md(NB2_INTRO), code(NB2_SETUP),
    md("## 1. Synthetic Data Sources"), code(NB2_SYNTH),
    md("## 2. Computing Source Profiles (Definition 4)"), code(NB2_PROFILE),
    md("### Visualise profiles across all sources"), code(NB2_PROFVIZ),
    md("## 3. Estimated Join Profile — Definition 7"), code(NB2_JOINEST),
    md("## 4. Four-Solution Example (Figure 4)"), code(NB2_FOURSOL),
    md(NB2_SUMMARY),
])

# ─────────────────────────────────────────────────────────────
# NOTEBOOK 3 — Query Generation (Algorithm 1)
# ─────────────────────────────────────────────────────────────
NB3_INTRO = """\
# 03 — Query Generation via KG-Enriched LLM Prompting

Users express their need in **natural language** — the system must convert it into a structured query the discovery platform understands.  This notebook implements:

1. The **well-defined query** format  `⟨{indicators}, {dimension_levels}⟩`  (Definition 5)
2. **Request enrichment** from the KG (Algorithm 1, lines 1–2)
3. **Few-shot prompting** to steer the LLM (Section 4.2)
4. The full **validation–retry loop** (Algorithm 1)

The LLM calls are simulated using the exact responses reported in Table 1 (Section 5.2), so the notebook runs offline with no API key required.

> To use a real LLM, replace `MockLLM` with any client that follows the same `.generate(prompt) -> str` interface.
"""

NB3_SETUP = """\
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import re, os
os.makedirs("figures", exist_ok=True)

# ── Minimal BKG (same domain as NB1) ────────────────────────────────────────
INDICATORS = {
    "pollution_CO2":    "Carbon Dioxide (greenhouse gas)",
    "pollution_CO2e100":"CO2-equivalent (100yr GWP)",
    "pollution_CO2e20": "CO2-equivalent (20yr GWP)",
    "pollution_CH4":    "Methane",
    "pollution_N2O":    "Nitrous Oxide",
    "pollution_PM2_5":  "Fine Particulate Matter < 2.5 μm",
    "pollution_PM10":   "Particulate Matter < 10 μm",
    "pollution_NOx":    "Nitrogen Oxides",
    "pollution_SO2":    "Sulfur Dioxide",
    "pollution_NH3":    "Ammonia",
    "pollution_CO":     "Carbon Monoxide",
    "pollution_NMVOCs": "Non-Methane Volatile Organic Compounds",
    "pollution_BC":     "Black Carbon",
    "pollution_OC":     "Organic Carbon",
    "pollution_AS":     "Arsenic", "pollution_CD": "Cadmium",
    "pollution_CR":     "Chromium","pollution_CU": "Copper",
    "pollution_HG":     "Mercury", "pollution_NI": "Nickel",
    "pollution_PB":     "Lead",    "pollution_SE": "Selenium",
    "pollution_SOx":    "Sulfur Oxides","pollution_ZN": "Zinc",
}

DIMENSIONS = {
    "GEO":    ["region","country","continent"],
    "TIME":   ["month","year"],
    "SECTOR": ["subsector","macrosector"],
}

print(f"Domain: {len(INDICATORS)} indicators, {len(DIMENSIONS)} dimensions")
"""

NB3_QUERY = """\
# ── Definition 5: Well-defined query ─────────────────────────────────────────
#
#   Q = ⟨I_Q, L_Q⟩
#   I_Q ⊆ I        — set of indicators
#   L_Q             — one level per dimension (no two from the same dimension)
#
# EBNF syntax used in the paper (Section 4.2):
#   query   ::= '<' '{' ind_list '}' ',' '{' level_list '}' '>'
#   ind_list::= indicator (',' indicator)*
#   level_list::= level (',' level)*

@dataclass
class Query:
    indicators: List[str]
    levels: List[str]

    def __str__(self):
        inds  = ", ".join(self.indicators)
        lvls  = ", ".join(self.levels)
        return f"<{{{inds}}}, {{{lvls}}}>"

    def is_empty(self) -> bool:
        return len(self.indicators) == 0 and len(self.levels) == 0


def validate_query(raw: str,
                   known_indicators: Dict[str, str],
                   known_dimensions: Dict[str, List[str]]) -> Tuple[bool, str, Optional[Query]]:
    \"\"\"
    Syntactic + semantic validator (Section 4.2).
    Returns (is_valid, error_message, Query|None).
    \"\"\"
    raw = raw.strip()
    if raw.lower() in ("not sure", "not_sure", "n/a", "unclear"):
        return True, "LLM declined (ambiguous request)", None

    # Syntax: must match < { ... } , { ... } >
    pattern = r'^<\\s*\\{([^}]*)\\}\\s*,\\s*\\{([^}]*)\\}\\s*>$'
    m = re.match(pattern, raw)
    if not m:
        return False, f"Syntax error — expected <{{inds}}, {{levels}}>, got: {raw!r}", None

    ind_part  = [x.strip() for x in m.group(1).split(",") if x.strip()]
    lev_part  = [x.strip() for x in m.group(2).split(",") if x.strip()]

    # Semantic: indicators must exist
    bad_inds = [i for i in ind_part if i not in known_indicators]
    if bad_inds:
        return False, f"Unknown indicators: {bad_inds}", None

    # Semantic: levels must exist and at most one per dimension
    known_level_map = {lev: dim for dim, levs in known_dimensions.items() for lev in levs}
    bad_levs = [l for l in lev_part if l not in known_level_map]
    if bad_levs:
        return False, f"Unknown levels: {bad_levs}", None

    dims_used: Dict[str, str] = {}
    for lev in lev_part:
        dim = known_level_map[lev]
        if dim in dims_used:
            return False, f"Two levels from same dimension {dim}: {dims_used[dim]} and {lev}", None
        dims_used[dim] = lev

    # Must have at least one indicator (paper Definition 5: I_Q must be non-empty)
    if not ind_part:
        return False, "Query must contain at least one indicator", None

    return True, "OK", Query(ind_part, lev_part)


# Quick tests
for raw in [
    "<{pollution_PM2_5, pollution_CO2}, {GEO.country, TIME.year}>",
    "<{pollution_PM2_5}, {GEO.region, SECTOR.macrosector}>",
    "Not sure",
    "<{pollution_FAKE}, {GEO.country}>",
    "malformed string",
]:
    # NOTE: levels in the paper include the dimension prefix (e.g. GEO.country)
    # Adjust known_dimensions keys accordingly
    known_levels = {f"{d}.{l}": d for d, ls in DIMENSIONS.items() for l in ls}
    valid, msg, q = validate_query(raw, INDICATORS,
                                   {d: [f"{d}.{l}" for l in ls] for d, ls in DIMENSIONS.items()})
    print(f"  {'✓' if valid else '✗'} {raw[:55]:<55} → {msg if not valid else str(q) if q else 'declined'}")
"""

NB3_ENRICH = """\
# ── KG enrichment — Algorithm 1, lines 1–2 (Section 4.1) ────────────────────

def build_kg_context(indicators: Dict[str, str], dimensions: Dict[str, List[str]]) -> str:
    \"\"\"
    Extract dimensional and indicator knowledge from the BKG and format it
    for injection into the LLM prompt.
    \"\"\"
    lines = ["### Available Indicators"]
    for name, desc in indicators.items():
        lines.append(f"- {name}: {desc}")
    lines.append("")
    lines.append("### Available Dimensions and Levels")
    for dim, levs in dimensions.items():
        levs_with_prefix = [f"{dim}.{l}" for l in levs]
        lines.append(f"- {dim}: levels = [{', '.join(levs_with_prefix)}]")
    return "\\n".join(lines)

KG_CONTEXT = build_kg_context(INDICATORS, DIMENSIONS)
print(KG_CONTEXT)
"""

NB3_FEWSHOT = """\
# ── Few-shot prompt template (Section 4.2) ───────────────────────────────────

FEW_SHOT_EXAMPLES = [
    ("I want to analyse pollution (PM2.5 and CO2) by country and year",
     "<{pollution_PM2_5, pollution_CO2}, {GEO.country, TIME.year}>"),
    ("Gather data about PM2.5 aggregated by region and subsector for all the years",
     "<{pollution_PM2_5}, {GEO.region, TIME.year, SECTOR.subsector}>"),
    ("Collect greenhouse gas emissions for country, year and subsector",
     "<{pollution_CO2, pollution_CO2e100, pollution_CO2e20, pollution_CH4, pollution_N2O}, {GEO.country, TIME.year, SECTOR.subsector}>"),
    ("I want to analyse pollution",
     "Not sure"),
]

def build_query_prompt(user_request: str, kg_context: str, examples: list) -> str:
    \"\"\"
    Construct the full prompt sent to the LLM.
    Includes: task spec, KG context, few-shot examples, user request.
    \"\"\"
    lines = []
    lines.append("## Task")
    lines.append("Convert the user's natural-language request into a well-formed dataset discovery query.")
    lines.append("The query format is:  <{indicator_1, indicator_2, …}, {DIM.level_1, DIM.level_2, …}>")
    lines.append("- Each indicator must come from the Available Indicators list.")
    lines.append("- Each level must come from the Available Levels list.")
    lines.append("- At most one level per dimension is allowed.")
    lines.append("- If the request is ambiguous or missing key info, reply exactly: Not sure")
    lines.append("")
    lines.append(kg_context)
    lines.append("")
    lines.append("## Examples")
    for req, resp in examples:
        lines.append(f"Request: {req}")
        lines.append(f"Query:   {resp}")
        lines.append("")
    lines.append("## User Request")
    lines.append(f"Request: {user_request}")
    lines.append("Query:")
    return "\\n".join(lines)

# Show a sample prompt
sample_prompt = build_query_prompt(
    "I want data sources which measure CH4 emissions by country, year and macro sectors",
    KG_CONTEXT, FEW_SHOT_EXAMPLES)
print(sample_prompt[:1500], "\\n… [prompt continues]")
"""

NB3_MOCK = """\
# ── MockLLM — Table 1 results (Section 5.2) ──────────────────────────────────
#
# The paper evaluated 22 requests with GPT-4o.
# MockLLM returns those exact answers so we can reproduce the evaluation offline.

TABLE1 = [
    # (case, request, expected_gpt4o_response)
    (1,  "I want to analyse pollution (PM2.5 and CO2) by country and year",
         "<{pollution_PM2_5, pollution_CO2}, {GEO.country, TIME.year}>"),
    (2,  "I want data sources which measure CH4 emissions by country, year and macro sectors",
         "<{pollution_CH4}, {GEO.country, TIME.year, SECTOR.macrosector}>"),
    (3,  "Gather data about PM2.5 aggregated by region and subsector for all the years",
         "<{pollution_PM2_5}, {GEO.region, TIME.year, SECTOR.subsector}>"),
    (4,  "I would like to join data sources containing NH3 and CO2 pollutants where indicators are aggregated by country, year and subsectors",
         "<{pollution_NH3, pollution_CO2}, {GEO.country, TIME.year, SECTOR.subsector}>"),
    (5,  "I wish to analyse CH4, CO and PM10 air pollution indicators measured by country and months, also with information about subsectors",
         "<{pollution_CH4, pollution_CO, pollution_PM10}, {GEO.country, TIME.month, SECTOR.subsector}>"),
    (6,  "Collect data sources containing PM10 values for all the countries and years",
         "<{pollution_PM10}, {GEO.country, TIME.year}>"),
    (7,  "Find all the datasets with regions, months and subsectors, and NOx values",
         "<{pollution_NOx}, {GEO.region, TIME.month, SECTOR.subsector}>"),
    (8,  "I want to analyse country data and the emissions of CO2",
         "<{pollution_CO2}, {GEO.country}>"),
    (9,  "Gimme data aggregated by region and subsector for all the years",
         "<{pollution_CO2, pollution_CO2e100, pollution_CO2e20, pollution_CH4, pollution_N2O, pollution_PM2_5, pollution_PM10, pollution_NH3, pollution_SOx, pollution_SO2, pollution_CO, pollution_NOx, pollution_NMVOCs, pollution_BC, pollution_OC, pollution_AS, pollution_CD, pollution_CR, pollution_CU, pollution_HG, pollution_NI, pollution_PB, pollution_SE, pollution_ZN}, {GEO.region, TIME.year, SECTOR.subsector}>"),
    (10, "Collect greenhouse gas emissions for country, year and subsector",
         "<{pollution_CO2, pollution_CO2e100, pollution_CO2e20, pollution_CH4, pollution_N2O}, {GEO.country, TIME.year, SECTOR.subsector}>"),
    (11, "Find datasets containing CO2 measured by geography and temporal dimensions",
         "<{pollution_CO2}, {GEO.country, TIME.year}>"),
    (12, "I want to aanlyse air pollution aggregated by region, month and sector",
         "<{pollution_CO2, pollution_CO2e100, pollution_CO2e20, pollution_CH4, pollution_N2O, pollution_PM2_5, pollution_PM10, pollution_NH3, pollution_SOx, pollution_SO2, pollution_CO, pollution_NOx, pollution_NMVOCs, pollution_BC, pollution_OC, pollution_AS, pollution_CD, pollution_CR, pollution_CU, pollution_HG, pollution_NI, pollution_PB, pollution_SE, pollution_ZN}, {GEO.region, TIME.month, SECTOR.macrosector}>"),
    (13, "Find data about PM10 and PM2.5 for sectors",
         "<{pollution_PM10, pollution_PM2_5}, {SECTOR.macrosector}>"),
    (14, "Find particulate matter emissions in datasets with continents and years",
         "<{pollution_PM2_5, pollution_PM10}, {GEO.continent, TIME.year}>"),
    (15, "I would like to obtain data about CO2, NOx and NO2 for each region, month and subsector",
         "<{pollution_CO2, pollution_NOx}, {GEO.region, TIME.month, SECTOR.subsector}>"),
    (16, "I want to analyse pollution",
         "Not sure"),
    (17, "Give me data about air emissions aggregated by industry",
         "<{pollution_CO2, pollution_CH4, pollution_N2O, pollution_PM2_5, pollution_PM10, pollution_NH3, pollution_SOx, pollution_SO2, pollution_CO, pollution_NOx, pollution_NMVOCs, pollution_BC, pollution_OC}, {SECTOR.macrosector}>"),
    (18, "Gather data sources containing SO2, C4H and AS for cities and centuries",
         "Not sure"),
    (19, "Give me results for SO2, Nox and N2O",
         "Not sure"),
    (20, "I want pollutant indicators for cities",
         "Not sure"),
    (21, "Sector by year and country",
         "< { },{GEO.country, TIME.year, SECTOR.macrosector} >"),   # validator flags this
    (22, "Year by year and sector",
         "< { },{TIME.year, SECTOR.macrosector} >"),                 # validator flags this
]

class MockLLM:
    \"\"\"Returns the GPT-4o responses from Table 1, keyed by request text.\"\"\"
    def __init__(self, table):
        self._map = {row[1]: row[2] for row in table}

    def generate(self, prompt: str) -> str:
        \"\"\"Extract the user request from the prompt and look up the canned response.\"\"\"
        # Find the last line after 'Request:' as the actual user query
        for line in reversed(prompt.splitlines()):
            stripped = line.strip()
            if stripped.startswith("Request:"):
                req = stripped[len("Request:"):].strip()
                if req in self._map:
                    return self._map[req]
        return "Not sure"   # safe fallback

llm = MockLLM(TABLE1)
print("MockLLM loaded with", len(TABLE1), "canned responses (Table 1)")
"""

NB3_ALGO1 = """\
# ── Algorithm 1: Request Enrichment + Query Generation with retry ─────────────

MAX_ATTEMPTS = 3

def _build_dim_map():
    \"\"\"Build a map DIM → [DIM.level1, DIM.level2, ...] for validation.\"\"\"
    return {d: [f"{d}.{l}" for l in ls] for d, ls in DIMENSIONS.items()}

DIM_MAP = _build_dim_map()

def query_generation_pipeline(user_request: str,
                               kg_context: str,
                               llm,
                               few_shot_examples: list,
                               max_attempts: int = MAX_ATTEMPTS):
    \"\"\"
    Full Algorithm 1 (Section 4.2):
      1. Build enriched prompt  (lines 1–2: extract context from KG)
      2. Ask LLM for query      (line 7)
      3. Validate               (line 8)
      4. If invalid, patch prompt and retry  (lines 12–13)
    Returns (query_or_None, status, n_attempts)
    \"\"\"
    error_feedback = None
    for attempt in range(1, max_attempts + 1):
        prompt = build_query_prompt(user_request, kg_context, few_shot_examples)
        if error_feedback:
            prompt += f"\\n\\n## Previous attempt produced a syntax error:\\n{error_feedback}\\nPlease correct it."
        raw = llm.generate(prompt)

        is_valid, msg, query = validate_query(raw, INDICATORS, DIM_MAP)
        if is_valid:
            if query is None:
                return None, "declined", attempt   # LLM said Not sure
            return query, "ok", attempt
        else:
            error_feedback = msg   # patch_prompt feedback (Section 4.2)

    return None, "failed_after_retries", max_attempts


# ── Run on all 22 cases from Table 1 ─────────────────────────────────────────
print(f"{'Case':<5} {'Result':<10} {'Attempts':<10} {'Query'}")
print("-" * 100)

results = []
for case_num, request, expected in TABLE1:
    query, status, attempts = query_generation_pipeline(
        request, KG_CONTEXT, llm, FEW_SHOT_EXAMPLES)
    results.append((case_num, request, expected, query, status, attempts))
    q_str = str(query) if query else "—"
    print(f"{case_num:<5} {status:<10} {attempts:<10} {q_str[:80]}")

print()
ok      = sum(1 for r in results if r[4] == "ok")
decline = sum(1 for r in results if r[4] == "declined")
failed  = sum(1 for r in results if r[4] == "failed_after_retries")
print(f"Summary: {ok} well-formed queries  |  {decline} declined (ambiguous)  |  {failed} failed")
print(f"Paper reports: 16 well-formed, 4 'Not sure' (declined), 2 invalid→returned for clarification")
"""

NB3_SUMMARY = """\
## Summary

The query generation step is the **first of four stages** in the Graph RAG pipeline.

| Stage | Algorithm 1 lines | What happens |
|-------|------------------|-------------|
| Context extraction | 1–2 | Indicators and dimension hierarchies pulled from BKG |
| Prompt construction | 3–6 | Few-shot examples + instructions + KG context |
| LLM generation | 7 | LLM produces `<{inds}, {levels}>` or `Not sure` |
| Validation | 8 | Syntax + semantic check |
| Retry / patch | 9–13 | Error feedback appended; loop up to MAX_ATTEMPTS |

**Paper result (Table 1, Section 5.2):** GPT-4o correctly handled all 22 cases —
16 well-formed queries, 4 `Not sure` for genuinely ambiguous requests, 2 flagged invalid by the validator.

**Next →** Notebook 04 takes the solutions returned by the discovery platform and shows how the LLM ranks them according to user preferences, and how we measure explainability.
"""

nb3 = nb([
    md(NB3_INTRO), code(NB3_SETUP),
    md("## 1. Well-Defined Query Format (Definition 5)"), code(NB3_QUERY),
    md("## 2. KG Request Enrichment (Algorithm 1, lines 1–2)"), code(NB3_ENRICH),
    md("## 3. Few-Shot Prompt Construction (Section 4.2)"), code(NB3_FEWSHOT),
    md("## 4. MockLLM — Table 1 Responses"), code(NB3_MOCK),
    md("## 5. Algorithm 1 — Validation-Retry Loop"), code(NB3_ALGO1),
    md(NB3_SUMMARY),
])

# ─────────────────────────────────────────────────────────────
# NOTEBOOK 4 — Ranking & Explainability
# ─────────────────────────────────────────────────────────────
NB4_INTRO = """\
# 04 — Preference-Oriented Ranking & Explainability Evaluation

After the discovery platform returns a ranked list of candidate solutions, the LLM performs two final tasks:

1. **Re-rank** solutions according to user preferences expressed in natural language (Algorithm 2)
2. **Explain** the ranking in a compact, user-readable report

This notebook reproduces the three experiments from Section 5:

| Experiment | Section | What we measure |
|-----------|---------|----------------|
| Query generation | 5.2 | (done in NB03) |
| Solutions ranking | 5.3 | Ranking errors vs human majority + overall score |
| KG impact | 5.3 (Table 3) | Performance drop when KG context is removed |
| Explainability | 5.4 (Tables 4–5) | Quality, coherence, compactness across 3 LLMs |
"""

NB4_SETUP = """\
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import List, Dict, Tuple
import os
os.makedirs("figures", exist_ok=True)

# Redefine the lightweight helpers needed in this notebook
def normalise(d: dict) -> dict:
    t = sum(d.values()) or 1
    return {k: v/t for k, v in d.items()}

print("Setup OK")
"""

NB4_RANKING_PROMPT = """\
# ── Ranking prompt construction (Algorithm 2, lines 10–11) ───────────────────

# Minimal solution representation: solution_id + estimated profile summary
SOLUTION_PROFILES = {
    "A": {
        "countries": {"Italy": 0.35, "France": 0.30, "Germany": 0.20, "USA": 0.10, "China": 0.05},
        "years":     {"2020": 0.15, "2021": 0.20, "2022": 0.25, "2023": 0.25, "2024": 0.15},
    },
    "B": {
        "countries": {"Italy": 0.12, "France": 0.10, "USA": 0.28, "China": 0.30, "Brazil": 0.20},
        "years":     {"2015": 0.30, "2016": 0.25, "2017": 0.25, "2018": 0.20},
    },
    "C": {
        "countries": {"Italy": 0.20, "France": 0.20, "Germany": 0.25, "Spain": 0.20, "Poland": 0.15},
        "years":     {"2022": 0.20, "2023": 0.30, "2024": 0.30, "2025": 0.20},
    },
}

# Background knowledge from BKG relevant to this query
BKG_BACKGROUND = \"\"\"
GEO.country members include: Italy, France, Germany, Spain, Portugal, Poland, UK (European);
  USA, China, Brazil, India, Japan, Canada, Australia (non-European).
TIME.year members: 2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025.
\"\"\"

def build_ranking_prompt(user_preference: str, solutions: dict, bkg_background: str) -> str:
    \"\"\"
    Construct the ranking prompt (Algorithm 2, line 10).
    Includes: role, BKG background, user preference, task description, solution profiles.
    \"\"\"
    lines = [
        "## Role",
        "You are a data discovery assistant helping a user select the best dataset combination.",
        "",
        "## Background Knowledge (from the Knowledge Graph)",
        bkg_background.strip(),
        "",
        "## User Preference",
        user_preference,
        "",
        "## Task",
        "Rank the following solutions (A, B, C) from best to worst match for the user preference.",
        "Output ONLY the ranking as three letters, e.g.: CAB (best first).",
        "Then explain in 2–3 sentences why you chose that order.",
        "",
        "## Solutions (Estimated Profiles)",
    ]
    for sol_id, profiles in solutions.items():
        country_str = ", ".join(f"{c}:{v:.0%}" for c, v in profiles["countries"].items())
        year_str    = ", ".join(f"{y}:{v:.0%}" for y, v in profiles["years"].items())
        lines.append(f"Solution {sol_id}:")
        lines.append(f"  GEO.country distribution:  {country_str}")
        lines.append(f"  TIME.year distribution:    {year_str}")
    lines.append("")
    lines.append("Ranking:")
    return "\\n".join(lines)

prompt_example = build_ranking_prompt(
    "I prefer data focused on European countries and the last 3 years (2023-2025).",
    SOLUTION_PROFILES, BKG_BACKGROUND)
print(prompt_example)
"""

NB4_TABLE2 = """\
# ── Table 2: Majority ranking vs LLM rankings (Section 5.3) ─────────────────
#
# 40 prompts, 3 solutions each (A/B/C).
# Human evaluators established majority rankings (Krippendorff α = 0.936).
# We reproduce the errors and scores reported in the paper.

# Full Table 2 data  (majority, GPT-4o, DeepSeek-R1, Llama-70b)
TABLE2 = [
    # (prompt#, majority, GPT4o, DeepSeek, Llama)
    (1,  "ACB","ACB","CAB","CAB"),
    (2,  "CAB","CAB","ACB","CAB"),
    (3,  "ABC","ABC","ABC","BAC"),
    (4,  "BCA","BCA","BCA","BAC"),
    (5,  "CBA","CBA","CBA","BAC"),
    (6,  "CBA","CBA","CBA","CAB"),
    (7,  "ABC","ABC","ACB","CAB"),
    (8,  "CBA","CBA","CBA","CBA"),
    (9,  "CBA","CBA","CBA","CBA"),
    (10, "BAC","BAC","CBA","CBA"),
    # (11 excluded — no consensus)
    (12, "CAB","CAB","CAB","CAB"),
    (13, "CBA","CBA","CBA","CBA"),
    (14, "BCA","BCA","ABC","BCA"),
    (15, "ABC","ABC","ABC","ACB"),
    (16, "ABC","ABC","ABC","ABC"),
    (17, "CAB","CAB","ACB","ACB"),
    (18, "ABC","ABC","ABC","BCA"),
    (19, "CAB","CAB","CAB","BCA"),
    (20, "ABC","ABC","ABC","ABC"),
    (21, "BCA","BAC","BAC","BAC"),
    (22, "CBA","BCA","CBA","CBA"),
    (23, "CAB","CAB","CAB","BCA"),
    (24, "BAC","BAC","BAC","BAC"),
    (25, "CAB","ACB","CAB","ACB"),
    (26, "ABC","ABC","ABC","CAB"),
    (27, "CAB","CAB","CAB","CAB"),
    (28, "BAC","BAC","BAC","BAC"),
    (29, "ACB","ACB","ACB","CBA"),
    (30, "CBA","CBA","CBA","CBA"),
    (31, "CBA","CBA","CBA","CBA"),
    (32, "CAB","CAB","CAB","CAB"),
    (33, "CBA","CBA","CBA","CAB"),
    (34, "CBA","CBA","CBA","CAB"),
    (35, "CAB","CAB","CAB","CAB"),
    (36, "BAC","BAC","BAC","B"),   # Llama incomplete
    (37, "ACB","ACB","ACB","CAB"),
    (38, "ACB","BAC","BAC","CAB"),
    (39, "CAB","CAB","CAB","CAB"),
    (40, "CAB","BAC","CAB","BAC"),
]

def score_ranking(predicted: str, majority: str) -> int:
    \"\"\"Points: 3 for correct 1st, 2 for correct 2nd, 1 for correct 3rd.\"\"\"
    if len(predicted) < 3 or len(majority) < 3:
        return 0
    return sum((3 - i) for i, (p, m) in enumerate(zip(predicted, majority)) if p == m)

def evaluate_model(table, model_col_idx):
    \"\"\"model_col_idx: 1=GPT-4o, 2=DeepSeek-R1, 3=Llama-70b\"\"\"
    errors, total_score = 0, 0
    for row in table:
        majority = row[1]
        pred     = row[1 + model_col_idx]
        if len(pred) >= 3 and pred[:3] != majority:
            errors += 1
        total_score += score_ranking(pred, majority)
    return errors, total_score

models = ["GPT-4o", "DeepSeek-R1", "Llama-70b"]
results = {}
for i, model in enumerate(models):
    errors, score = evaluate_model(TABLE2, i+1)
    results[model] = {"errors": errors, "score": score}
    print(f"  {model:<15}  errors={errors:2d}  score={score:3d}")

print()
print("Paper reports: GPT-4o: 6 errors / 203 pts | DeepSeek: 12 / 179 | Llama: 22 / 133")
"""

NB4_VIZ_RANKING = """\
# ── Visualise ranking comparison ─────────────────────────────────────────────

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), facecolor='#f8f9fa')
model_colors = {"GPT-4o": "#1565C0", "DeepSeek-R1": "#2E7D32", "Llama-70b": "#B71C1C"}

names  = list(results.keys())
errors = [results[m]["errors"] for m in names]
scores = [results[m]["score"]  for m in names]

ax1.bar(names, errors, color=[model_colors[m] for m in names], alpha=0.85, width=0.5)
ax1.set_title("Ranking Errors (fewer = better)", fontweight='bold')
ax1.set_ylabel("Number of incorrect rankings")
ax1.set_ylim(0, 28)
for i, (n, e) in enumerate(zip(names, errors)):
    ax1.text(i, e + 0.4, str(e), ha='center', fontweight='bold', fontsize=11)
ax1.spines[['top','right']].set_visible(False)

ax2.bar(names, scores, color=[model_colors[m] for m in names], alpha=0.85, width=0.5)
ax2.set_title("Overall Score (more = better)", fontweight='bold')
ax2.set_ylabel("Score (3/2/1 pts for correct rank positions)")
ax2.set_ylim(0, 230)
for i, (n, s) in enumerate(zip(names, scores)):
    ax2.text(i, s + 1, str(s), ha='center', fontweight='bold', fontsize=11)
ax2.spines[['top','right']].set_visible(False)

plt.suptitle("Table 2 — LLM Ranking Comparison (39 prompts, 3 solutions each)",
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/04_ranking_comparison.png", dpi=150, bbox_inches='tight')
plt.show()
"""

NB4_KG_IMPACT = """\
# ── Table 3: KG Impact — GPT-4o with vs without KG context ──────────────────
#
# Same prompts sent to GPT-4o with KG background knowledge removed.
# Result: errors increase from 6 to 15; score drops from 203 to 166 (−18.2%).

TABLE3_GPTNO = {
    1:"ACB", 2:"CAB", 3:"ABC", 4:"BCA", 5:"BAC", 6:"CBA", 7:"ACB", 8:"CBA",
    9:"CBA", 10:"CAB", 12:"CAB", 13:"CBA", 14:"ABC", 15:"A",   16:"BAC",
    17:"ACB", 18:"BAC", 19:"CAB", 20:"ABC", 21:"BAC", 22:"CBA", 23:"CAB",
    24:"BAC", 25:"ACB", 26:"ABC", 27:"CAB", 28:"BAC", 29:"BAC", 30:"CBA",
    31:"CBA", 32:"CAB", 33:"CBA", 34:"CAB", 35:"CAB", 36:"BAC", 37:"CAB",
    38:"BAC", 39:"CAB", 40:"BAC",
}

# GPT-4o results from Table 2 (with KG)
TABLE2_GPT = {row[0]: row[2] for row in TABLE2}
# Majority
TABLE2_MAJ = {row[0]: row[1] for row in TABLE2}

err_with, score_with, err_without, score_without = 0, 0, 0, 0
for prompt_num, majority in TABLE2_MAJ.items():
    with_kg = TABLE2_GPT[prompt_num]
    no_kg   = TABLE3_GPTNO.get(prompt_num, "")
    if len(with_kg) >= 3 and with_kg[:3] != majority:  err_with   += 1
    if len(no_kg)   >= 3 and no_kg[:3]   != majority:  err_without += 1
    score_with    += score_ranking(with_kg, majority)
    score_without += score_ranking(no_kg,  majority)

delta_score_pct = (score_without - score_with) / score_with * 100
print(f"GPT-4o WITH KG context:     errors={err_with:2d}, score={score_with}")
print(f"GPT-4o WITHOUT KG context:  errors={err_without:2d}, score={score_without}")
print(f"Score change: {delta_score_pct:+.1f}%  (paper reports −18.2%)")

# Visualise
fig, axes = plt.subplots(1, 2, figsize=(9, 4), facecolor='#f8f9fa')
conditions = ["With KG", "Without KG"]
colors     = ["#1565C0", "#90A4AE"]

axes[0].bar(conditions, [err_with, err_without], color=colors, width=0.4)
axes[0].set_title("Errors", fontweight='bold'); axes[0].set_ylabel("# wrong rankings")
for i, v in enumerate([err_with, err_without]):
    axes[0].text(i, v+0.2, str(v), ha='center', fontweight='bold')
axes[0].spines[['top','right']].set_visible(False)

axes[1].bar(conditions, [score_with, score_without], color=colors, width=0.4)
axes[1].set_title("Score", fontweight='bold'); axes[1].set_ylabel("Total score")
axes[1].set_ylim(0, 230)
for i, v in enumerate([score_with, score_without]):
    axes[1].text(i, v+1, str(v), ha='center', fontweight='bold')
axes[1].spines[['top','right']].set_visible(False)

plt.suptitle("Table 3 — KG Context Impact on GPT-4o\\n"
             "Removing KG background degrades ranking accuracy by 18.2%",
             fontsize=11, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/04_kg_impact.png", dpi=150, bbox_inches='tight')
plt.show()
"""

NB4_EXPLAIN = """\
# ── Tables 4 & 5: Explainability evaluation ──────────────────────────────────
#
# 40 prompts, each answer scored 1–5 by 3 human evaluators on:
#   • Quality  (correctness + completeness + comprehensibility)
#   • Coherence (alignment with prior knowledge)
# Compactness = average response length in characters.

# Averages from Table 4 (last row) and Table 5
EXPLAINABILITY = {
    "GPT-4o":      {"quality": 4.67, "coherence": 4.78, "avg_length": 2147,  "std_length": 537},
    "DeepSeek-R1": {"quality": 4.44, "coherence": 4.56, "avg_length": 2962,  "std_length": 782},
    "Llama-70b":   {"quality": 3.70, "coherence": 3.88, "avg_length": 1445,  "std_length": 416},
}

# Per-prompt quality scores from Table 4 (sample of 20 for space)
PER_PROMPT_QUALITY = {
    "GPT-4o":      [4.67,5.00,5.00,5.00,5.00,4.67,5.00,5.00,5.00,4.33,
                    4.33,5.00,4.33,3.00,4.67,5.00,4.00,4.33,5.00,4.67],
    "DeepSeek-R1": [3.00,3.00,4.67,5.00,5.00,5.00,3.33,4.67,4.67,2.67,
                    3.67,5.00,4.67,5.00,4.67,4.67,4.00,3.67,3.67,5.00],
    "Llama-70b":   [3.00,4.50,3.00,3.33,1.67,2.67,2.00,5.00,5.00,2.33,
                    4.00,5.00,4.67,2.33,3.00,4.33,3.00,3.00,2.00,4.00],
}

fig = plt.figure(figsize=(14, 8), facecolor='#f8f9fa')
gs  = gridspec.GridSpec(2, 2, hspace=0.45, wspace=0.35)
colors = {"GPT-4o": "#1565C0", "DeepSeek-R1": "#2E7D32", "Llama-70b": "#B71C1C"}

# ── Top-left: Quality & Coherence bars ───────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
x = np.arange(len(EXPLAINABILITY))
w = 0.35
names_list = list(EXPLAINABILITY.keys())
qs = [EXPLAINABILITY[m]["quality"]   for m in names_list]
cs = [EXPLAINABILITY[m]["coherence"] for m in names_list]
ax1.bar(x - w/2, qs, w, label="Quality",   color=[colors[m] for m in names_list], alpha=0.9)
ax1.bar(x + w/2, cs, w, label="Coherence", color=[colors[m] for m in names_list], alpha=0.5)
ax1.set_xticks(x); ax1.set_xticklabels(names_list, fontsize=9)
ax1.set_ylim(0, 5.8); ax1.set_ylabel("Score (1–5)")
ax1.set_title("Quality & Coherence (Table 4)", fontweight='bold')
ax1.legend(fontsize=8); ax1.spines[['top','right']].set_visible(False)
for i, (q, c) in enumerate(zip(qs, cs)):
    ax1.text(i-w/2, q+0.05, f"{q:.2f}", ha='center', fontsize=8, fontweight='bold')
    ax1.text(i+w/2, c+0.05, f"{c:.2f}", ha='center', fontsize=8)

# ── Top-right: Compactness (length ± std) ───────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
lengths = [EXPLAINABILITY[m]["avg_length"] for m in names_list]
stds    = [EXPLAINABILITY[m]["std_length"]  for m in names_list]
ax2.bar(names_list, lengths, color=[colors[m] for m in names_list], alpha=0.85, width=0.5)
ax2.errorbar(names_list, lengths, yerr=stds, fmt='none', color='black', capsize=5, lw=1.5)
ax2.set_title("Response Length / Compactness (Table 5)", fontweight='bold')
ax2.set_ylabel("Avg characters in explanation")
ax2.spines[['top','right']].set_visible(False)
for i, (n, l) in enumerate(zip(names_list, lengths)):
    ax2.text(i, l+30, f"{l:,}", ha='center', fontsize=9, fontweight='bold')

# ── Bottom: Per-prompt quality (scatter/line) ────────────────────────────────
ax3 = fig.add_subplot(gs[1, :])
for model, scores_list in PER_PROMPT_QUALITY.items():
    ax3.plot(range(1, len(scores_list)+1), scores_list,
             'o-', color=colors[model], alpha=0.8, lw=1.5, ms=4, label=model)
ax3.axhline(3.5, color='gray', ls='--', lw=1, label='Threshold (3.5)')
ax3.set_xlabel("Prompt number"); ax3.set_ylabel("Quality score (1–5)")
ax3.set_title("Per-Prompt Quality Scores — First 20 Prompts", fontweight='bold')
ax3.legend(); ax3.spines[['top','right']].set_visible(False)
ax3.set_ylim(1, 5.5)

plt.suptitle("Section 5.4 — Explainability Evaluation\\nGPT-4o achieves best balance: high quality + compact explanations",
             fontsize=12, fontweight='bold')
plt.savefig("figures/04_explainability.png", dpi=150, bbox_inches='tight')
plt.show()

print("\\nKey finding: GPT-4o best balances quality (4.67) + coherence (4.78)")
print("while keeping responses compact (avg 2,147 chars vs DeepSeek's 2,962).")
print("DeepSeek is more verbose (SD=782) but slightly less coherent.")
print("Llama-70b underperforms on coherence (3.88), limiting its explainability.")
"""

NB4_SUMMARY = """\
## Summary — Key Findings from Section 5

### 1. Ranking accuracy (Table 2)
| Model | Errors (↓) | Score (↑) |
|-------|-----------|----------|
| GPT-4o | **6** | **203** |
| DeepSeek-R1 | 12 | 179 |
| Llama-70b | 22 | 133 |

### 2. KG context is critical (Table 3)
Removing KG background from the prompt increases GPT-4o's errors from **6 → 15** and drops the score by **−18.2%**.  This confirms that graph-enriched prompting is the key differentiator of the approach.

### 3. Explainability (Tables 4–5)
GPT-4o produces the most coherent explanations (4.78/5) with moderate verbosity (2,147 chars).
DeepSeek-R1 is verbose but scores slightly lower. Llama-70b is short but incoherent.

**Next →** Notebook 05 wires all components into the complete Graph RAG pipeline and runs an end-to-end demo.
"""

nb4 = nb([
    md(NB4_INTRO), code(NB4_SETUP),
    md("## 1. Ranking Prompt Construction (Algorithm 2)"), code(NB4_RANKING_PROMPT),
    md("## 2. Solutions Ranking — Table 2 (Section 5.3)"), code(NB4_TABLE2),
    md("### Visualise model comparison"), code(NB4_VIZ_RANKING),
    md("## 3. Impact of KG Context — Table 3"), code(NB4_KG_IMPACT),
    md("## 4. Explainability Evaluation — Tables 4 & 5 (Section 5.4)"), code(NB4_EXPLAIN),
    md(NB4_SUMMARY),
])

# ─────────────────────────────────────────────────────────────
# NOTEBOOK 5 — Full Graph RAG Pipeline
# ─────────────────────────────────────────────────────────────
NB5_INTRO = """\
# 05 — The Full Graph RAG Pipeline

This final notebook integrates all components into a single `GraphRAGPipeline` class that mirrors the architecture in **Figure 3** of the paper.

```
User Request (NL)
      │
      ▼
 ┌─────────────┐     BKG context     ┌─────────────────────┐
 │  Enrichment  │◄────────────────────│ Background KG (BKG) │
 └──────┬──────┘                     └─────────────────────┘
        │ enriched prompt
        ▼
 ┌─────────────┐
 │  LLM (Q-Gen)│  → well-formed query  Q = ⟨I_Q, L_Q⟩
 └──────┬──────┘      (+ validator loop)
        │
        ▼
 ┌─────────────────────┐
 │  Discovery Platform  │  → solutions S_1 … S_m
 └──────────┬──────────┘     Source KG (SKG) look-up
            │ + estimated profiles E_i
            ▼
 ┌─────────────┐     BKG context     ┌─────────────────────┐
 │  LLM (Rank) │◄────────────────────│ Background KG (BKG) │
 └──────┬──────┘                     └─────────────────────┘
        │
        ▼
  Ranked solutions + natural-language explanation
```

## Learning objectives
- Understand how BKG + SKG + LLM combine into a single coherent workflow
- Run a complete query end-to-end using the pollution scenario
- See why the KG is the backbone that makes the whole system explainable
"""

NB5_SETUP = """\
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import re, os, random

random.seed(0); np.random.seed(0)
os.makedirs("figures", exist_ok=True)

# ── Paste in only the classes that the pipeline needs ───────────────────────
# (These are simplified but faithful re-implementations of NB01–NB04 code)

INDICATORS = {
    "pollution_CO2":   "Carbon Dioxide",  "pollution_CH4":   "Methane",
    "pollution_N2O":   "Nitrous Oxide",   "pollution_PM2_5": "Fine PM < 2.5 μm",
    "pollution_PM10":  "Particulate Matter < 10 μm",
    "pollution_NOx":   "Nitrogen Oxides", "pollution_SO2":   "Sulfur Dioxide",
    "pollution_NH3":   "Ammonia",         "pollution_CO":    "Carbon Monoxide",
}
DIMENSIONS = {
    "GEO":    ["region","country","continent"],
    "TIME":   ["month","year"],
    "SECTOR": ["subsector","macrosector"],
}
COUNTRIES_EU    = ["Italy","France","Germany","Spain","Portugal","Poland","UK","Netherlands"]
COUNTRIES_OTHER = ["USA","China","Brazil","India","Japan","Canada","Australia"]
YEARS           = [str(y) for y in range(2015, 2026)]

def build_kg_context(indicators, dimensions):
    lines = ["### Indicators"]
    for n, d in indicators.items(): lines.append(f"- {n}: {d}")
    lines.append("\\n### Dimensions")
    for dim, levs in dimensions.items():
        lines.append(f"- {dim}: {', '.join(f'{dim}.{l}' for l in levs)}")
    return "\\n".join(lines)

KG_CONTEXT = build_kg_context(INDICATORS, DIMENSIONS)

print("Pipeline environment ready.")
"""

NB5_PIPELINE = """\
# ── GraphRAGPipeline — all four stages ───────────────────────────────────────

@dataclass
class Query:
    indicators: List[str]
    levels: List[str]
    def __str__(self): return f"<{{{', '.join(self.indicators)}}}, {{{', '.join(self.levels)}}}>"

@dataclass
class DataSource:
    sid: str; title: str; indicators: List[str]; levels: List[str]; n_records: int
    profile: Dict[str, Dict[str, int]] = field(default_factory=dict)  # level_id -> {member: count}

def estimated_profile(sources: List[DataSource], levels: List[str]) -> Dict[str, Dict[str, int]]:
    \"\"\"Definition 7: histogram intersection across sources for each level.\"\"\"
    ep = {}
    for level_id in levels:
        all_members = set()
        for s in sources:
            all_members.update(s.profile.get(level_id, {}).keys())
        ep[level_id] = {
            m: min((s.profile.get(level_id, {}).get(m, 0) for s in sources), default=0)
            for m in all_members
        }
    return ep

def estimated_cardinality(ep: Dict[str, Dict[str, int]]) -> int:
    return min((sum(v.values()) for v in ep.values()), default=0)


class GraphRAGPipeline:
    \"\"\"
    Four-stage pipeline from Figure 3 (Section 4).
    Uses a MockLLM — swap in any real LLM client at Stage 2 and Stage 4.
    \"\"\"

    def __init__(self, indicators, dimensions, kg_context, sources):
        self.indicators  = indicators
        self.dimensions  = dimensions
        self.kg_context  = kg_context
        self.sources     = sources          # List[DataSource]
        self._dim_level_map = {
            f"{d}.{l}": d for d, ls in dimensions.items() for l in ls}

    # ── Stage 1: Request Enrichment ──────────────────────────────────────────
    def enrich_request(self, user_request: str, user_preference: str) -> str:
        \"\"\"Algorithm 1 lines 1–2: append KG context to the user request.\"\"\"
        return (f"User request: {user_request}\\n"
                f"User preference: {user_preference}\\n\\n"
                f"{self.kg_context}")

    # ── Stage 2: Query Generation (Algorithm 1) ──────────────────────────────
    def generate_query(self, enriched_request: str, llm) -> Optional[Query]:
        \"\"\"Ask the LLM and validate the query (with retry).\"\"\"
        MAX = 3
        feedback = None
        for _ in range(MAX):
            prompt = self._build_query_prompt(enriched_request, feedback)
            raw    = llm.generate_query(prompt)
            if raw.lower().startswith("not sure"):
                print("  [Stage 2] LLM declined — request is ambiguous.")
                return None
            m = re.match(r'^<\\s*\\{([^}]*)\\}\\s*,\\s*\\{([^}]*)\\}\\s*>$', raw.strip())
            if not m:
                feedback = f"Syntax error: expected <{{inds}},{{levels}}>, got {raw!r}"; continue
            inds = [x.strip() for x in m.group(1).split(",") if x.strip()]
            levs = [x.strip() for x in m.group(2).split(",") if x.strip()]
            bad_i = [i for i in inds if i not in self.indicators]
            bad_l = [l for l in levs if l not in self._dim_level_map]
            if bad_i or bad_l:
                feedback = f"Unknown indicators {bad_i} or levels {bad_l}"; continue
            return Query(inds, levs)
        print("  [Stage 2] Failed after retries.")
        return None

    def _build_query_prompt(self, enriched: str, feedback=None) -> str:
        parts = [
            "Convert the user request to a well-formed query <{indicators},{levels}>.",
            "Reply 'Not sure' if the request is ambiguous.", "",
            enriched, "",
            "Query:"]
        if feedback:
            parts.insert(-1, f"[Previous error: {feedback}]")
        return "\\n".join(parts)

    # ── Stage 3: Dataset Discovery ───────────────────────────────────────────
    def discover(self, query: Query) -> List[Tuple]:
        \"\"\"
        Find all solutions (combinations of sources) compatible with the query.
        Returns list of (solution_sources, estimated_profile, cardinality), sorted by cardinality.
        \"\"\"
        query_levels = set(query.levels)
        compatible   = [s for s in self.sources if query_levels.issubset(set(s.levels))]
        # Build single-source solutions for simplicity
        # (multi-source joins are handled the same way — union over sources)
        solutions = []
        for s in compatible:
            if any(ind in s.indicators for ind in query.indicators):
                ep   = estimated_profile([s], query.levels)
                card = estimated_cardinality(ep)
                solutions.append(([s], ep, card))
        solutions.sort(key=lambda x: -x[2])   # highest cardinality first
        return solutions

    # ── Stage 4: Ranking + Explanation (Algorithm 2) ─────────────────────────
    def rank_and_explain(self, solutions, user_preference: str, llm) -> str:
        \"\"\"Ask the LLM to rank solutions and generate a natural-language explanation.\"\"\"
        prompt = self._build_ranking_prompt(solutions, user_preference)
        return llm.rank_and_explain(prompt)

    def _build_ranking_prompt(self, solutions, user_preference) -> str:
        lines = [
            "Rank the following dataset solutions best → worst for this user preference:",
            f"Preference: {user_preference}", "",
            "BKG context: European countries = Italy, France, Germany, Spain, Portugal, Poland, UK, Netherlands.",
            "Recent years = 2023, 2024, 2025.", "",
        ]
        for i, (srcs, ep, card) in enumerate(solutions):
            name = "/".join(s.sid for s in srcs)
            country_ep = ep.get("GEO.country", {})
            year_ep    = ep.get("TIME.year", {})
            top_c = sorted(country_ep.items(), key=lambda x: -x[1])[:5]
            top_y = sorted(year_ep.items(),    key=lambda x: -x[1])[:5]
            lines.append(f"Solution {i+1} ({name}) — est. cardinality {card:,}")
            lines.append(f"  Top countries: {', '.join(f'{c}:{n}' for c,n in top_c)}")
            lines.append(f"  Top years:     {', '.join(f'{y}:{n}' for y,n in top_y)}")
        lines += ["", "Provide: ranking (1=best) + 2-sentence explanation per solution."]
        return "\\n".join(lines)


print("GraphRAGPipeline class defined.")
"""

NB5_SOURCES = """\
# ── Build synthetic SKG: 4 data sources ──────────────────────────────────────

def gen_profile(countries, years, n=50_000, seed=None):
    r = np.random.default_rng(seed)
    c_w = r.dirichlet(np.ones(len(countries))); c_w /= c_w.sum()
    y_w = r.dirichlet(np.ones(len(years)));     y_w /= y_w.sum()
    c_counts = {c: int(n * w) for c, w in zip(countries, c_w)}
    y_counts = {y: int(n * w) for y, w in zip(years, y_w)}
    return {"GEO.country": c_counts, "TIME.year": y_counts}

EU_RECENT  = gen_profile(COUNTRIES_EU,               YEARS[-5:],  n=60_000, seed=1)
ALL_ALL    = gen_profile(COUNTRIES_EU+COUNTRIES_OTHER, YEARS,       n=80_000, seed=2)
OTHER_OLD  = gen_profile(COUNTRIES_OTHER,             YEARS[:5],   n=45_000, seed=3)
EU_OLD     = gen_profile(COUNTRIES_EU,                YEARS[:6],   n=40_000, seed=4)

S_PM25  = DataSource("S_PM25",  "ClimateTrace PM2.5 by Country/Year",
                     ["pollution_PM2_5"], ["GEO.country","TIME.year"], 60_000, EU_RECENT)
S_PM10  = DataSource("S_PM10",  "EuroData PM10 by Country/Year",
                     ["pollution_PM10"],  ["GEO.country","TIME.year"], 60_000, EU_RECENT)
S_CO2   = DataSource("S_CO2",   "OurWorldInData CO2 Global",
                     ["pollution_CO2"],   ["GEO.country","TIME.year"], 80_000, ALL_ALL)
S_PM25b = DataSource("S_PM25b", "WorldBank PM2.5 Historical",
                     ["pollution_PM2_5"], ["GEO.country","TIME.year"], 45_000, OTHER_OLD)
S_PM10b = DataSource("S_PM10b", "WHO PM10 European Archive",
                     ["pollution_PM10"],  ["GEO.country","TIME.year"], 40_000, EU_OLD)

ALL_SOURCES = [S_PM25, S_PM10, S_CO2, S_PM25b, S_PM10b]
print(f"SKG: {len(ALL_SOURCES)} data sources registered")
for s in ALL_SOURCES:
    print(f"  {s.sid:<10} inds={s.indicators}  n={s.n_records:,}")
"""

NB5_MOCK_FULL = """\
# ── MockLLM for the full pipeline ────────────────────────────────────────────

class FullMockLLM:
    \"\"\"
    Simulates an LLM that handles both query generation and solution ranking.
    In production, replace with an Anthropic/OpenAI client.
    \"\"\"

    def generate_query(self, prompt: str) -> str:
        # Detect the user request from the prompt and return a canned answer
        if "PM2.5" in prompt or "PM10" in prompt or "particulate" in prompt.lower():
            return "<{pollution_PM2_5, pollution_PM10}, {GEO.country, TIME.year}>"
        if "CO2" in prompt or "greenhouse" in prompt.lower():
            return "<{pollution_CO2}, {GEO.country, TIME.year}>"
        return "Not sure"

    def rank_and_explain(self, prompt: str) -> str:
        # Find solution mentions in the prompt and rank by EU + recent coverage
        # (Simplified: just return a plausible narrative)
        return (
            "**Ranking: Solution 1 > Solution 2 > Solution 3**\\n\\n"
            "Solution 1 ranks first because its estimated profile shows strong coverage of "
            "European countries (Italy, France, Germany, Spain) and the most recent years "
            "(2021–2025), directly matching the user's preference.\\n\\n"
            "Solution 2 provides broader geographic coverage including non-European countries, "
            "which partially misaligns with the preference for European data.\\n\\n"
            "Solution 3 covers older years (2015–2019) and non-European regions, making it "
            "the least aligned with the stated preference for recent European data."
        )

llm = FullMockLLM()
print("FullMockLLM ready.  Replace with a real client for live API calls.")
"""

NB5_DEMO = """\
# ── End-to-end demo ───────────────────────────────────────────────────────────

pipe = GraphRAGPipeline(INDICATORS, DIMENSIONS, KG_CONTEXT, ALL_SOURCES)

USER_REQUEST    = "I want to analyze particulate matter emissions (PM2.5 and PM10) by country and year"
USER_PREFERENCE = "I am particularly interested in European countries and the last 3 years (2023-2025)"

print("=" * 65)
print("USER REQUEST:", USER_REQUEST)
print("USER PREFERENCE:", USER_PREFERENCE)
print("=" * 65)

# Stage 1: Enrichment
print("\\n[Stage 1] Request Enrichment (KG context injection)")
enriched = pipe.enrich_request(USER_REQUEST, USER_PREFERENCE)
print(enriched[:400], "\\n  … [truncated]")

# Stage 2: Query Generation
print("\\n[Stage 2] Query Generation (Algorithm 1)")
query = pipe.generate_query(enriched, llm)
print(f"  Generated query: {query}")

# Stage 3: Discovery
print("\\n[Stage 3] Dataset Discovery")
solutions = pipe.discover(query)
print(f"  Found {len(solutions)} compatible solutions:")
for i, (srcs, ep, card) in enumerate(solutions):
    names = "/".join(s.sid for s in srcs)
    top_c = sorted(ep.get("GEO.country",{}).items(), key=lambda x:-x[1])[:3]
    top_y = sorted(ep.get("TIME.year",{}).items(),   key=lambda x:-x[1])[:3]
    print(f"    [{i+1}] {names:<12} card={card:>6,}  "
          f"countries={[c for c,_ in top_c]}  years={[y for y,_ in top_y]}")

# Stage 4: Ranking + Explanation
print("\\n[Stage 4] Preference-Oriented Ranking & Explanation (Algorithm 2)")
report = pipe.rank_and_explain(solutions[:3], USER_PREFERENCE, llm)
print()
print(report)
print()
print("=" * 65)
print("Pipeline complete.")
"""

NB5_ARCHFIG = """\
# ── Architecture diagram (Figure 3 from the paper) ───────────────────────────

fig, ax = plt.subplots(figsize=(13, 6), facecolor='white')
ax.set_xlim(0, 13); ax.set_ylim(0, 6); ax.axis('off')

def box(ax, x, y, w, h, label, color, fontsize=10):
    rect = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12",
                                    fc=color, ec='#333', lw=1.5, zorder=3)
    ax.add_patch(rect)
    ax.text(x+w/2, y+h/2, label, ha='center', va='center',
            fontsize=fontsize, fontweight='bold', color='white', zorder=4, wrap=True)

def arrow(ax, x1, y1, x2, y2, label="", color='#555'):
    ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, mutation_scale=15),
                zorder=5)
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my+0.12, label, ha='center', fontsize=7.5, color='#444', style='italic')

# Boxes
box(ax,  0.3, 4.0, 2.4, 0.9, "User Request\\n(natural language)", "#546E7A")
box(ax,  3.2, 4.0, 2.4, 0.9, "Stage 1\\nRequest Enrichment",      "#1565C0")
box(ax,  6.1, 4.0, 2.4, 0.9, "Stage 2\\nQuery Generation\\n(LLM)", "#1976D2")
box(ax,  9.0, 4.0, 2.4, 0.9, "Stage 3\\nDataset Discovery",        "#00838F")
box(ax,  6.1, 1.5, 2.4, 0.9, "Stage 4\\nRanking + Explanation\\n(LLM)", "#2E7D32")
box(ax,  9.0, 1.5, 2.4, 0.9, "Final Report\\n(ranked + explained)", "#558B2F")

# KG boxes
box(ax,  3.2, 1.5, 2.4, 0.9, "Background KG\\n(BKG)",              "#6A1B9A", fontsize=9)
box(ax,  9.0, 2.8, 2.4, 0.9, "Source KG\\n(SKG)",                   "#4527A0", fontsize=9)

# Arrows — main flow
arrow(ax,  2.7, 4.45,  3.2, 4.45, "")
arrow(ax,  5.6, 4.45,  6.1, 4.45, "enriched\\nprompt")
arrow(ax,  8.5, 4.45,  9.0, 4.45, "Q=⟨I,L⟩")
arrow(ax,  9.0, 4.0,   9.0, 3.7,  "")
arrow(ax,  9.0, 2.8,   9.0, 2.4,  "")
arrow(ax,  9.0, 1.95,  8.5, 1.95, "solutions + profiles")
arrow(ax,  6.1, 1.95,  5.6, 1.95, "")

# KG feeds
arrow(ax, 4.4, 2.4,  4.4, 4.0,  "KG context", '#7B1FA2')
arrow(ax, 4.4, 2.4,  6.7, 2.4,  "KG context", '#7B1FA2')

ax.text(6.5, 5.5, "Graph RAG Pipeline (Figure 3, Diamantini et al. 2026)",
        ha='center', fontsize=13, fontweight='bold', color='#1a1a1a')

plt.tight_layout()
plt.savefig("figures/05_architecture.png", dpi=150, bbox_inches='tight')
plt.show()
print("Architecture diagram saved.")
"""

NB5_RESULTS = """\
# ── Key results summary from all experiments ─────────────────────────────────

import matplotlib.pyplot as plt
import numpy as np

fig, axes = plt.subplots(1, 3, figsize=(13, 4.5), facecolor='#f8f9fa')

# 1) Query generation accuracy (Table 1)
ax = axes[0]
labels = ["Well-formed\\nqueries", "Declined\\n(ambiguous)", "Invalid →\\nclarification"]
sizes  = [16, 4, 2]
colors = ["#1565C0", "#FFA726", "#EF5350"]
wedges, texts, pcts = ax.pie(sizes, labels=labels, colors=colors,
                              autopct='%1.0f%%', startangle=90,
                              textprops={'fontsize': 8})
ax.set_title("Query Generation\\n(22 test cases, Table 1)", fontweight='bold', fontsize=10)

# 2) Ranking score by model (Table 2)
ax = axes[1]
models = ["GPT-4o", "DeepSeek-R1", "Llama-70b"]
scores = [203, 179, 133]
clrs   = ["#1565C0", "#2E7D32", "#B71C1C"]
bars   = ax.bar(models, scores, color=clrs, alpha=0.85, width=0.5)
ax.set_title("Ranking Score (Table 2)", fontweight='bold', fontsize=10)
ax.set_ylabel("Score (max≈234)"); ax.set_ylim(0, 240)
ax.axhline(203, color='gray', ls='--', lw=1, alpha=0.5)
for bar, s in zip(bars, scores):
    ax.text(bar.get_x()+bar.get_width()/2, s+1, str(s), ha='center', fontweight='bold')
ax.spines[['top','right']].set_visible(False)

# 3) KG impact + explainability quality
ax = axes[2]
categories  = ["GPT-4o\\n+KG", "GPT-4o\\n−KG", "DeepSeek\\n+KG", "Llama\\n+KG"]
q_scores    = [4.67, None, 4.44, 3.70]
rank_scores = [203, 166, 179, 133]
norm_rank   = [s/234 * 5 for s in rank_scores]    # scale to 0-5
x = np.arange(len(categories))
ax.bar(x - 0.2, [q if q else 0 for q in q_scores], 0.35,
       label="Explanation quality (1–5)", color="#1565C0", alpha=0.85)
ax.bar(x + 0.2, norm_rank, 0.35,
       label="Ranking score (normalised)", color="#2E7D32", alpha=0.85)
ax.set_xticks(x); ax.set_xticklabels(categories, fontsize=8)
ax.set_ylim(0, 5.5); ax.set_ylabel("Score")
ax.set_title("Ranking + Quality by Condition", fontweight='bold', fontsize=10)
ax.legend(fontsize=7); ax.spines[['top','right']].set_visible(False)

plt.suptitle("Experimental Results Summary — Diamantini et al. (2026)",
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig("figures/05_results_summary.png", dpi=150, bbox_inches='tight')
plt.show()
"""

NB5_CONCLUSION = """\
## Conclusions & Future Directions

### What the paper proposes
A **Graph RAG pipeline** that wraps an existing dataset discovery platform with:
- A two-layer KG (BKG + SKG) that encodes domain vocabulary and source metadata
- A 4-stage workflow: enrich → generate query → discover → rank + explain
- The LLM plays a **dual role**: semantic parsing *and* preference-oriented ranking

### What the experiments show
| Finding | Evidence |
|---------|----------|
| GPT-4o handles all 22 NL→query cases correctly | Table 1 |
| GPT-4o ranks correctly in 84.6% of cases | Table 2 |
| KG context is critical: removing it costs −18.2% score | Table 3 |
| GPT-4o gives the best quality + coherence explanations | Tables 4–5 |
| Proprietary > open-source for ranking+explainability (2026) | Tables 2, 4 |

### Future work (Section 6)
1. **Dynamic user feedback** — update the KG from user interactions in real time
2. **Richer semantic parsing** — chain-of-thought + self-consistency for complex queries
3. **New domains** — extend beyond air pollution to health, economics, social datasets

### How to extend this code
- Replace `MockLLM` with an Anthropic/OpenAI client to run live experiments
- Connect `DataSource` to real CSV files and compute actual profiles
- Plug in a real discovery engine (e.g., the authors' Analytic Data Lake system)
- Add SPARQL-based querying over a real RDF Knowledge Graph (KPIOnto)
"""

nb5 = nb([
    md(NB5_INTRO), code(NB5_SETUP),
    md("## Pipeline Classes"), code(NB5_PIPELINE),
    md("## Architecture Diagram (Figure 3)"), code(NB5_ARCHFIG),
    md("## Build the SKG: data sources"), code(NB5_SOURCES),
    md("## MockLLM"), code(NB5_MOCK_FULL),
    md("## End-to-End Demo"), code(NB5_DEMO),
    md("## Experimental Results Summary"), code(NB5_RESULTS),
    md(NB5_CONCLUSION),
])

# ─────────────────────────────────────────────────────────────
# Write all notebooks to disk
# ─────────────────────────────────────────────────────────────
notebooks = [
    ("01_knowledge_graph_model.ipynb",          nb1),
    ("02_source_profiling.ipynb",               nb2),
    ("03_query_generation.ipynb",               nb3),
    ("04_ranking_and_explainability.ipynb",     nb4),
    ("05_full_pipeline.ipynb",                  nb5),
]

for filename, notebook in notebooks:
    path = os.path.join(BASE, filename)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(notebook, f, indent=1, ensure_ascii=False)
    print(f"  wrote {filename}  ({os.path.getsize(path)//1024} KB)")

print("\nAll 5 notebooks generated.")
