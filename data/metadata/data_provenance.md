# Data Provenance & Research Integrity Record

CircuitLoop strictly separates four categories of information across code, data, visualizations, and documentation:

| Category | Artifacts | Provenance / Source | Integrity Boundary |
|---|---|---|---|
| **1. Real Government & Geographic Data** | `data/raw/quebec.csv`, MRC seat coordinates, Gilan city centroids | MELCCFP (2023) *Tonnages éliminés par MRC* (`https://www.environnement.gouv.qc.ca/matieres/donnees-elimination/tonnages-2023-MRC.pdf`); WGS84 municipal centroids | Official public records. MELCCFP totals aggregate all ICI streams and do not isolate electronics/PCB scrap. |
| **2. Verified Published Literature Context** | `data/processed/regional_iran_case_study.json`, `data/metadata/gilan_data_collection_protocol.md`, `references/references.bib` | Peer-reviewed journals verified via Crossref / OpenAlex / DataCite APIs (Mohammadnejad 2009; Bakhshipour et al. 2021; Avarand et al. 2023; Javahershenas et al. 2020; Abedinzadeh & Feyzi 2026; Golhosseini & Ghazizade 2024; Mehr News 2025) | Zero Iranian factory-level records, partnerships, or deployments are fabricated. Northern Iran (Gilan) is explicitly framed as a **proposed comparative case study**. |
| **3. Synthetic Simulation Data** | `data/synthetic/factory_weeks.csv`, `factory_weeks.csv`, hypothetical regional hubs in GIS maps | Deterministic simulation (`circuitloop.simulate(seed=42)`) | Used solely to test forecasting, MILP, and spatial fairness methodology in a reproducible sandbox. Not real factory records. |
| **4. Estimated Scenario Outputs** | `data/processed/environmental_results.json`, `data/processed/milp_results.json` | Official default transport factors from UK DESNZ (2025) & US EPA GHG Emission Factors Hub (2025); parametric energy & metal recovery assumptions | Scenario estimates only, not measured industrial GHG reductions. EPA Table 9 and UK DESNZ waste factors exclude avoided virgin-production emissions. |

## AI-Assisted Development Disclosure
Software refactoring, modularization, test scaffolding, figure plotting scripts, and bilingual documentation editing in this repository were developed with AI coding assistance under human research direction. All academic references were independently resolved against live Crossref/OpenAlex/DataCite APIs, all emission factors were extracted directly from downloaded US EPA (2025) and UK DESNZ (2025) spreadsheets, and all experimental results were produced by executing the open-source Python code in this repository.
