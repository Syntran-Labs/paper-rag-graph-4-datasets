# Graph RAG for Dataset Discovery — Notebook Series

> **Part of [Syntran-Labs Paper Lab](https://github.com/Syntran-Labs) · [`paper-rag-graph-4-datasets`](https://github.com/Syntran-Labs/paper-rag-graph-4-datasets)**

> **Independent educational implementation.**
> This repository is an independent tutorial re-implementation of the concepts described in the paper below.
> It is **not** the official code released by the paper's authors, and is not affiliated with them or their institutions.
> All algorithms, definitions, and experimental data are faithfully reproduced from the published paper for educational purposes.

**Paper:** *A Graph RAG Approach to Enhance Explainability in Dataset Discovery*
Diamantini, Mele, Mircoli, Potena, Rossetti, Storti — *Data Science and Engineering* 11:30–52 (2026)
DOI: [10.1007/s41019-025-00313-x](https://doi.org/10.1007/s41019-025-00313-x)

---

## Scope

### What is reproduced

| Component | Paper reference | Notebook |
|-----------|----------------|---------|
| Two-layer Knowledge Graph (BKG + SKG) | Section 3, Definitions 1–4 | NB01 |
| Source profiling + histogram-intersection join estimator | Definition 7, Section 4.3.2 | NB02 |
| KG-enriched few-shot query generation (Algorithm 1) | Section 4.2 | NB03 |
| Preference-oriented ranking prompt (Algorithm 2) | Section 4.4 | NB04 |
| Table 1 — 22 NL→query test cases (GPT-4o responses) | Section 5.2 | NB03 |
| Table 2 — ranking errors/scores for GPT-4o, DeepSeek-R1, Llama-70b | Section 5.3 | NB04 |
| Table 3 — KG context ablation (−18.2% score without KG) | Section 5.3 | NB04 |
| Tables 4–5 — explainability quality, coherence, compactness | Section 5.4 | NB04 |
| End-to-end pipeline demo (Figure 3) | Section 4 | NB05 |

### What is NOT reproduced

- The full Analytic Data Lake / IDSS discovery platform (external system, not open-sourced)
- Live LLM API calls — all LLM outputs are simulated via `MockLLM` using exact values from the paper's tables
- Real dataset CSV files — synthetic data is generated at runtime with `numpy`
- Figure 1 and Figure 2 (paper diagrams, copyright) — NB01 recreates Fig. 2 from scratch in matplotlib
- SPARQL-based querying over a real RDF triplestore (KPIOnto ontology)

---

## What this series covers

The paper proposes a **Graph Retrieval-Augmented Generation (Graph RAG)** framework that helps users find relevant datasets in large, heterogeneous repositories (Data Lakes / Data Spaces) — and crucially, *explains* why each result was recommended.

The core idea: wrap an existing dataset discovery platform with a Knowledge Graph (KG) + LLM layer that (1) understands natural-language requests, (2) translates them into structured queries, and (3) ranks and explains the results according to user preferences.

These notebooks implement every piece of that system from scratch, using the paper's own pollution domain as the running example throughout.

---

## Notebook progression

The five notebooks build on each other sequentially. Each one introduces the concepts for one stage of the pipeline before the final notebook wires everything together.

```
NB01 — Knowledge Graph
       │
       ▼
NB02 — Source Profiling
       │
       ▼
NB03 — Query Generation
       │
       ▼
NB04 — Ranking & Explainability
       │
       ▼
NB05 — Full Pipeline (integrates NB01–NB04)
```

---

### 01 — Knowledge Graph Model

**Paper sections:** Section 3 (Data Model), Definitions 1–4, Section 4.1 (Request Enrichment)

Builds the two-layer Knowledge Graph that is the backbone of the entire framework.

| Layer | Name | Contains | Changes over time |
|-------|------|----------|-------------------|
| 1 | Background KG (BKG) | Indicators, dimensions, levels, members | Static — domain ontology |
| 2 | Source-related KG (SKG) | Dataset metadata + attribute-to-BKG mappings | Dynamic — one entry per dataset |

**What you implement:**
- `Member`, `Level`, `Dimension`, `Indicator` Python dataclasses (Definitions 1–2)
- `BackgroundKnowledgeGraph` with the full pollution domain: GEO (city → region → country → continent), TIME (day → month → year), SECTOR (subsector → macrosector), and 14 air-pollutant indicators
- `DataSource` with attribute mappings to the BKG (Definition 3)
- `bkg.context_string()` — the KG enrichment text injected into LLM prompts (Section 4.1, Algorithm 1 lines 1–2)

**Key output:** A visualisation of the three dimensional hierarchies and the context string that feeds every subsequent LLM call.

---

### 02 — Source Profiling & Estimated Join Profile

**Paper sections:** Definition 4 (Profile), Definition 7 (Estimated Profile), Section 4.3.2

Solves the problem of estimating join quality without executing the join — critical for Data Lake scale.

**What you implement:**
- `compute_profile(df, col, members)` — counts how often each KG member appears in a source column (Definition 4)
- `estimated_profile(sources, levels)` — the **histogram-intersection** estimator: `y_e(m) = min(o_1, …, o_n)` across all sources joining on level `L_j` (Definition 7)
- `estimated_cardinality` — sums the estimated profile to get a join size upper bound
- A reproduction of **Figure 4**: four solutions with contrasting geographic and temporal profiles, showing why Solution 2 (European, recent) ranks first for a user preferring "Europe, last 3 years"

**Key insight:** The histogram intersection is a conservative upper bound — it never overestimates, so good solutions are never discarded by pre-filtering.

---

### 03 — Query Generation via KG-Enriched LLM Prompting

**Paper sections:** Definition 5 (Well-Defined Query), Section 4.2, Algorithm 1

Takes a user's natural-language request and converts it into the structured query format the discovery platform understands.

**The query format (Definition 5):**
```
Q = ⟨{indicator_1, indicator_2, …}, {DIM.level_1, DIM.level_2, …}⟩
```
Example: `<{pollution_PM2_5, pollution_PM10}, {GEO.country, TIME.year}>`

**What you implement:**
- `Query` class + `validate_query()` — syntactic and semantic checks
- `build_kg_context()` — extracts indicator/dimension knowledge from the BKG for prompt enrichment
- `build_query_prompt()` — few-shot prompt template with 4 labelled examples
- `MockLLM` — offline simulation using the exact GPT-4o responses from Table 1
- `query_generation_pipeline()` — full **Algorithm 1** with validation-retry loop (up to 3 attempts, with error feedback patched into the prompt on each retry)

**What you reproduce:** All 22 test cases from Table 1 — 16 well-formed queries, 4 "Not sure" (genuinely ambiguous requests), 2 invalid queries correctly caught by the validator.

---

### 04 — Preference-Oriented Ranking & Explainability Evaluation

**Paper sections:** Section 4.4, Algorithm 2, Section 5.3–5.4, Tables 2–5

After the discovery platform returns candidate solutions, the LLM re-ranks them according to user preferences and explains the ranking in natural language.

**What you implement:**
- `build_ranking_prompt()` — ranking prompt that includes the user preference, BKG background knowledge, and the estimated profile of each solution (Algorithm 2, lines 10–11)
- Reproduction of **Table 2**: ranking errors and scores for GPT-4o (6 errors / 203 pts), DeepSeek-R1 (12 / 179), Llama-70b (22 / 133)
- Reproduction of **Table 3**: GPT-4o with vs. without KG context — removing the KG increases errors from 6 → 15 and drops the score by **−18.2%**
- Reproduction of **Tables 4–5**: quality (1–5), coherence (1–5), and response compactness (average characters) for all three models
- Krippendorff's α = 0.936 among human evaluators confirms rankings are consistent ground truth

**Key finding:** The KG context is not optional — it is the mechanism that makes the LLM produce accurate, explainable rankings.

---

### 05 — Full Graph RAG Pipeline

**Paper sections:** Section 4, Figure 3 (architecture), Section 6 (conclusions)

Integrates all four stages into a single `GraphRAGPipeline` class and runs an end-to-end demo.

**The four stages:**

| Stage | Algorithm | Input | Output |
|-------|-----------|-------|--------|
| 1 — Enrichment | Alg 1 lines 1–2 | NL request + BKG | Enriched prompt |
| 2 — Query generation | Alg 1 lines 6–13 | Enriched prompt + LLM | `Q = ⟨I_Q, L_Q⟩` |
| 3 — Discovery | Alg 2 lines 2–9 | Query + SKG | Solutions + estimated profiles |
| 4 — Ranking + explanation | Alg 2 lines 10–11 | Solutions + BKG + LLM | Ranked report |

**What you implement:**
- `GraphRAGPipeline` — orchestrates all four stages
- Architecture diagram (matplotlib recreation of Figure 3)
- End-to-end demo: `"I want to analyze particulate matter (PM2.5 and PM10) by country and year"` with preference `"European countries, last 3 years"`
- Results summary chart comparing all experimental outcomes

---

## Running the notebooks

### Requirements

```bash
pip install -r requirements.txt
```

The notebooks use: `numpy`, `pandas`, `matplotlib`.
No API key is needed — the `MockLLM` classes simulate LLM responses using the exact outputs reported in the paper's tables.

### Recommended order

Run them in sequence (01 → 05). Each notebook is self-contained — it re-defines the classes it needs — but the concepts build progressively and later notebooks reference results from earlier ones.

---

## Switching from MockLLM to a real model

Every LLM call in the notebooks is isolated behind a simple interface. Replacing `MockLLM` with a real model requires changing **one class** in each notebook.

### The interface

```python
# Notebook 03 — query generation
class MockLLM:
    def generate(self, prompt: str) -> str: ...

# Notebook 05 — full pipeline
class FullMockLLM:
    def generate_query(self, prompt: str) -> str: ...
    def rank_and_explain(self, prompt: str) -> str: ...
```

### Option A — Anthropic Claude (recommended)

Install the SDK and set your key:

```bash
pip install anthropic
export ANTHROPIC_API_KEY="sk-ant-..."
```

Replace `MockLLM` in **Notebook 03**:

```python
import anthropic

class ClaudeLLM:
    def __init__(self, model="claude-sonnet-4-6"):
        self.client = anthropic.Anthropic()
        self.model  = model

    def generate(self, prompt: str) -> str:
        message = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text.strip()

llm = ClaudeLLM()
```

Replace `FullMockLLM` in **Notebook 05**:

```python
class ClaudeFullLLM:
    def __init__(self, model="claude-sonnet-4-6"):
        self.client = anthropic.Anthropic()
        self.model  = model

    def _call(self, prompt: str, max_tokens: int) -> str:
        msg = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return msg.content[0].text.strip()

    def generate_query(self, prompt: str) -> str:
        return self._call(prompt, max_tokens=256)

    def rank_and_explain(self, prompt: str) -> str:
        return self._call(prompt, max_tokens=1024)

llm = ClaudeFullLLM()
```

### Option B — OpenAI GPT-4o (used in the paper)

Install the SDK and set your key:

```bash
pip install openai
export OPENAI_API_KEY="sk-..."
```

```python
from openai import OpenAI

class GPT4oLLM:
    def __init__(self, model="gpt-4o"):
        self.client = OpenAI()
        self.model  = model

    def _call(self, prompt: str, max_tokens: int) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            max_tokens=max_tokens,
            messages=[{"role": "user", "content": prompt}],
        )
        return resp.choices[0].message.content.strip()

    # Use as generate() for NB03, or generate_query()/rank_and_explain() for NB05
    def generate(self, prompt: str)        -> str: return self._call(prompt, 256)
    def generate_query(self, prompt: str)  -> str: return self._call(prompt, 256)
    def rank_and_explain(self, prompt: str)-> str: return self._call(prompt, 1024)

llm = GPT4oLLM()
```

### Tip — prompt caching

For Notebook 03 the KG context string is identical across all 22 test cases. With the Anthropic SDK you can cache it to avoid re-billing the same tokens on every call:

```python
import anthropic

class CachedClaudeLLM:
    def __init__(self, kg_context: str, model="claude-sonnet-4-6"):
        self.client     = anthropic.Anthropic()
        self.model      = model
        self.kg_context = kg_context   # will be cached after first call

    def generate(self, prompt: str) -> str:
        # Split prompt: cached KG context prefix + dynamic user request suffix
        message = self.client.messages.create(
            model=self.model,
            max_tokens=512,
            system=[{
                "type": "text",
                "text": self.kg_context,
                "cache_control": {"type": "ephemeral"},   # cache this prefix
            }],
            messages=[{"role": "user", "content": prompt}],
        )
        return message.content[0].text.strip()
```

---

## Repository layout

```
paper-rag-graph-4-datasets/
├── README.md                          ← this file
├── LICENSE                            ← MIT
├── requirements.txt
├── gen_notebooks.py                   ← source of truth; run to regenerate all notebooks
├── 01_knowledge_graph_model.ipynb
├── 02_source_profiling.ipynb
├── 03_query_generation.ipynb
├── 04_ranking_and_explainability.ipynb
├── 05_full_pipeline.ipynb
└── figures/                           ← auto-created when notebooks run (gitignored)
    ├── 01_dimensional_hierarchies.png
    ├── 02_source_profiles.png
    ├── 02_four_solutions.png
    ├── 04_ranking_comparison.png
    ├── 04_kg_impact.png
    ├── 04_explainability.png
    ├── 05_architecture.png
    └── 05_results_summary.png
```

> The paper PDF is not included in the repository (copyright).
> Access it via DOI: [10.1007/s41019-025-00313-x](https://doi.org/10.1007/s41019-025-00313-x)
