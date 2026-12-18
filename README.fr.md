# CircuitLoop

**Apprentissage automatique et recherche opérationnelle pour la prévision des rebuts industriels, l'optimisation de l'économie circulaire et le développement régional durable.**

[![CI](https://github.com/rezvan1990/CircuitLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/rezvan1990/CircuitLoop/actions/workflows/ci.yml)
[![Démo interactive](https://img.shields.io/badge/D%C3%A9mo%20interactive-GitHub%20Pages-117a6b?logo=github)](https://rezvan1990.github.io/CircuitLoop/)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776ab?logo=python&logoColor=white)](https://www.python.org/)
[![Licence : MIT](https://img.shields.io/badge/Licence-MIT-0f3a33.svg)](LICENSE)
[![Données : Synthétiques](https://img.shields.io/badge/Donn%C3%A9es-Synth%C3%A9tiques%20(D%C3%A9clar%C3%A9es)-d97706.svg)](#6-description-du-jeu-de-donn%C3%A9es)

**Documentation :** [English](README.md) · **Français** | **Tableau de bord interactif :** [rezvan1990.github.io/CircuitLoop](https://rezvan1990.github.io/CircuitLoop/) | **Données :** [CSV synthétique](factory_weeks.csv) · [25 plans optimaux (JSON)](results.json)

---

## 1. Présentation du projet

**CircuitLoop** est un prototype de recherche reproductible reliant le **génie industriel**, l'**apprentissage automatique**, la **recherche opérationnelle**, l'**économie circulaire** et le **développement territorial durable**.

Il examine une question concrète de planification régionale :

> *Dans quelles conditions de portée logistique et de capacité six usines régionales d'assemblage électronique peuvent-elles retenir davantage de rebuts de cartes de circuits imprimés (PCB) dans un réseau régional mutualisé — sans agrandir les centres existants ?*

CircuitLoop couple un **modèle de prévision temporelle** à un **programme linéaire (PL) d'affectation spatiale** et rend les 25 scénarios de politique explorables via un **tableau de bord interactif bilingue (FR/EN)** autonome.

> **Déclaration sur les données synthétiques :** Toutes les coordonnées d'usines, séries hebdomadaires de production, masses de rebuts, capacités des centres et grilles tarifaires (CAD/kg) de ce dépôt sont **entièrement synthétiques** et générées de manière déterministe (`seed = 42`). Aucune donnée industrielle privée n'est utilisée, et les économies simulées ne démontrent pas une réduction réelle des déchets ni des émissions.

---

## 2. Objectifs de recherche

1. **Prévoir la génération hebdomadaire de rebuts industriels** à partir de variables disponibles au moment de la planification (identifiant d'usine, volume prévu, part d'assemblages complexes, semaines depuis la dernière maintenance) avec une séparation temporelle stricte.
2. **Formuler et résoudre un modèle d'optimisation circulaire** intégrant frais de traitement des centres, coûts de transport proportionnels à la distance, limites de capacité, rayon maximal de collecte et recours externe.
3. **Quantifier l'arbitrage entre coopération territoriale et investissement en capacité** : comparer l'élargissement de la portée de collecte (40 km → 60 km) à un agrandissement physique des centres (+25 %).
4. **Fournir un outil d'aide à la décision bilingue, auditable et interactif** permettant d'analyser les flux, les goulots d'étranglement et la sensibilité des politiques directement dans un navigateur.

---

## 3. Méthodologie

CircuitLoop suit une architecture en deux étapes (**Prévoir puis Optimiser**) :

1. **Étape 1 — Prévision temporelle (`circuitloop.forecast`, `circuitloop.evaluate_models`) :**
   - **Séparation temporelle :** Semaines 1 à 84 (504 usines-semaines) pour l'entraînement ; Semaines 85 à 104 (120 usines-semaines) réservées au test hors échantillon ; réentraînement sur les semaines 1 à 104 (624 lignes) pour prévoir la semaine 105.
   - **Modèle principal :** Forêt aléatoire (`RandomForestRegressor`, 150 arbres, `min_samples_leaf=3`, `random_state=42`) captant les interactions non linéaires entre volume, complexité et seuil de maintenance (`weeks_since_service >= 10`).
   - **Modèles de référence :** Régression Ridge (`alpha = 1.0`) et moyenne historique par usine.
2. **Étape 2 — Affectation par programmation linéaire (`circuitloop.plan`) :**
   - Résout un programme linéaire de transport avec prestataire externe via **SciPy HiGHS** sur une grille de $5 \times 5$ scénarios : rayons maximaux $R \in \{20, 40, 60, 90, 180\}\text{ km}$ et échelles de capacité $\alpha \in \{50, 75, 100, 125, 150\}\,\%$.

---

## 4. Modèle mathématique d'optimisation

### Ensembles et paramètres
- $I = \{1, \dots, 6\}$ : Usines électroniques ($\text{F01}$–$\text{F06}$) ; $J = \{1, 2, 3\}$ : Centres régionaux (A, B, C).
- $s_i \ge 0$ : Masse de rebuts prévue (kg) pour l'usine $i$ (semaine 105).
- $C_j \in \{54, 76, 47\}\text{ kg/sem.}$ : Capacité de base du centre $j$, modulée par $\alpha / 100$.
- $d_{ij} = 1{,}25 \cdot \|p_i - q_j\|_2$ : Distance routière estimée (km) entre l'usine $i$ et le centre $j$.
- $c_{ij} = c_j^{\text{hub}} + 0{,}014\, d_{ij}$ : Coût unitaire régional (CAD/kg), avec $c^{\text{hub}} = (1{,}22,\; 0{,}91,\; 1{,}07)$.
- $c^{\text{ext}} = 2{,}40\text{ CAD/kg}$ : Tarif du prestataire externe (capacité illimitée).

### Variables et formulation
Soit $x_{ij} \ge 0$ la masse (kg) envoyée de l'usine $i$ au centre $j$ et $e_i \ge 0$ la masse confiée au prestataire externe :

$$
\min_{x, e} \quad Z = \sum_{i \in I} \sum_{j \in J} c_{ij} x_{ij} + c^{\text{ext}} \sum_{i \in I} e_i
$$

Sous contraintes :
$$
\begin{aligned}
\sum_{j \in J} x_{ij} + e_i &= s_i && \forall i \in I && \text{(conservation de la masse)} \\
\sum_{i \in I} x_{ij} &\le \frac{\alpha}{100} C_j && \forall j \in J && \text{(capacité des centres)} \\
x_{ij} &= 0 && \forall (i,j) : d_{ij} > R && \text{(rayon maximal de collecte)} \\
x_{ij},\, e_i &\ge 0 && \forall i \in I,\, j \in J && \text{(non-négativité)}
\end{aligned}
$$

Par substitution ($e_i = s_i - \sum_j x_{ij}$), le solveur HiGHS maximise directement les économies hebdomadaires $\sum_{i,j} (c^{\text{ext}} - c_{ij}) x_{ij}$ par rapport à un traitement entièrement externe.

---

## 5. Architecture du système

```mermaid
flowchart LR
    A[Générateur synthétique<br/>circuitloop.simulate<br/>seed=42 · 630 usines-semaines] --> B[factory_weeks.csv]
    A --> C[Séparation temporelle<br/>Train : S1–S84 · Test : S85–S104]
    C --> D[Prévision ML & Références<br/>Forêt aléatoire · Ridge · Moyenne]
    D --> E[Prévision Semaine 105<br/>160,99 kg sur F01–F06]
    E --> F[Solveur PL SciPy HiGHS<br/>Grille 5x5 de politiques]
    F --> G[results.json<br/>25 plans optimaux + métriques]
    G --> H[Figures Matplotlib<br/>scripts/generate_figures.py]
    G --> I[Tableau de bord bilingue<br/>templates/dashboard.html.in -> docs/index.html]
    I --> J[Démo GitHub Pages<br/>FR / EN · Carte SVG · Export CSV]
```

---

## 6. Description du jeu de données

> **Avertissement :** Le jeu de données (`factory_weeks.csv`) est **100 % synthétique**. Il sert de banc d'essai transparent et reproductible sans divulguer de données industrielles confidentielles.

- **Structure :** 630 lignes (105 semaines × 6 usines). Les semaines 1 à 104 (624 lignes) contiennent les observations simulées ; la semaine 105 (6 lignes) laisse `scrap_kg` vide pour la prévision opérationnelle.
- **Variables :** `week`, `site` (0 à 5), `boards` (8 000 à 16 000 cartes), `complex_share` (0,100 à 0,900), `weeks_since_service` (cycle de 14 semaines), `scrap_kg` (loi binomiale à 0,14 kg/rebut avec seuil de maintenance à $\ge 10$ semaines et bruit gaussien $\sigma = 0{,}0012$).

---

## 7. Résultats expérimentaux

Tous les chiffres ci-dessous proviennent directement de l'exécution reproductible de `python circuitloop.py` (`seed = 42`).

### 7.1 Évaluation de la prévision (Semaines 85–104, $n = 120$ usines-semaines)

| Modèle | EAM / MAE (kg) | REQM / RMSE (kg) | $R^2$ | MAPE (%) |
|---|---:|---:|---:|---:|
| **Forêt aléatoire (150 arbres)** | **2,86** (2,8594) | **3,66** (3,6623) | **0,8745** | **11,46 %** |
| Régression Ridge ($\alpha = 1{,}0$) | 3,62 (3,6206) | 4,69 (4,6905) | 0,7942 | 13,92 % |
| Moyenne historique par usine | 7,49 (7,4854) | 9,38 (9,3814) | 0,1766 | 30,99 % |

- **Importance des variables (Gini, forêt aléatoire) :** `boards` **44,1 %**, `weeks_since_service` **32,3 %**, `complex_share` **15,9 %**, `site_id` **7,7 %**.
- **Prévision semaine 105 :** **160,99 kg** au total (`F01 : 21,52 · F02 : 20,27 · F03 : 38,16 · F04 : 22,91 · F05 : 31,72 · F06 : 26,41 kg`).

### 7.2 Scénarios d'optimisation régionale (Semaine 105)

| Distance max. | Capacité | Apport régional (kg) | Part régionale | Externe (kg) | Économies hebdo. (CAD) | Utilisation A / B / C (kg) |
|---:|---:|---:|---:|---:|---:|---|
| 20 km | 100 % | 44,43 | 27,6 % | 116,56 | 49,13 | 21,52 / 22,91 / 0,00 |
| 40 km | 50 % | 88,50 | 55,0 % | 72,49 | 96,04 | 27,00 / 38,00 / 23,50 |
| 40 km | 75 % | 132,75 | 82,5 % | 28,24 | 142,28 | 40,50 / 57,00 / 35,25 |
| **40 km** | **100 % (Réf.)** | **149,86** | **93,1 %** | **11,13** | **159,09** | **41,79 / 61,07 / 47,00 (C saturé)** |
| **60 km** | **100 % (Élargie)** | **160,99** | **100,0 %** | **0,00** | **167,38** | **41,79 / 72,20 / 47,00 (C saturé)** |
| **40 km** | **125 % (+25 %)** | **160,99** | **100,0 %** | **0,00** | **169,33** | **41,79 / 61,07 / 58,13** |

**Enseignement territorial clé :** À 40 km, le centre C est saturé (47,00 / 47,00 kg) alors que les centres A et B disposent d'une marge libre, obligeant l'usine périphérique F06 à externaliser 11,13 kg. Porter le rayon de coopération de **40 à 60 km** permet à F05 de réorienter 11,13 kg vers le centre B (à 45,77 km), libérant le centre C pour F06 et atteignant **100 % de valorisation régionale** (+8,29 CAD/sem.). Un agrandissement de **+25 %** de tous les centres à 40 km n'apporte que **1,95 CAD/sem.** de gain supplémentaire par rapport à l'élargissement du rayon.

---

## 8. Visualisations scientifiques

![Comparaison des modèles de prévision](docs/assets/fig1_forecast_benchmark.png)

![Surface d'optimisation et sensibilité](docs/assets/fig2_optimization_surface.png)

![Réseau spatial d'affectation 40 km vs 60 km](docs/assets/fig3_network_allocation.png)

---

## 9. Tableau de bord interactif

Accès direct à la démo en ligne : **[https://rezvan1990.github.io/CircuitLoop/](https://rezvan1990.github.io/CircuitLoop/)** (bascule **EN / FR**, carte réseau SVG dynamique, matrice de sensibilité cliquable et export CSV).

![Tableau de bord en français](docs/assets/dashboard_fr_overview.png)

![Tableau de bord scénario 60 km](docs/assets/dashboard_en_60km.png)

---

## 10. Installation et reproduction

```bash
git clone https://github.com/rezvan1990/CircuitLoop.git
cd CircuitLoop

python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest ruff

python circuitloop.py
python scripts/generate_figures.py
ruff check circuitloop.py scripts/ tests/test_circuitloop.py tests/test_browser.py
pytest -v
node tests/test_dashboard.cjs
```

---

## 11. Limites et perspectives de recherche

- **Validation empirique :** Les données étant synthétiques, une étude de terrain exigerait des relevés industriels anonymisés, des coûts routiers réels et la vérification de l'admissibilité réglementaire des centres.
- **Bilan environnemental :** L'apport régional mesure la masse orientée vers les centres, non le rendement matière ni les émissions de GES liées au transport. Un modèle **multi-objectif (coût + émissions)** permettrait d'arbitrer explicitement l'allongement des trajets.
- **Logistique discrète (PLNE / MILP) :** Les flux continus négligent les tailles minimales de collecte, les capacités des camions et le stockage multi-période.
- **Gouvernance territoriale :** L'implantation d'une symbiose industrielle requiert des mécanismes équitables de partage des économies (ex. valeur de Shapley) et de confidentialité des données entre PME centrales et périphériques.

---

## Licence

Distribué sous [licence MIT](LICENSE).
