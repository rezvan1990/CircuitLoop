# CircuitLoop : Apprentissage automatique et optimisation pour la fabrication durable et la gestion régionale des déchets industriels

[![CI](https://github.com/rezvan1990/CircuitLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/rezvan1990/CircuitLoop/actions/workflows/ci.yml)
[![Pages](https://github.com/rezvan1990/CircuitLoop/actions/workflows/pages.yml/badge.svg)](https://rezvan1990.github.io/CircuitLoop/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0f766e.svg)](LICENSE)

**Tableau de bord interactif en ligne (EN / FR) :** [https://rezvan1990.github.io/CircuitLoop/](https://rezvan1990.github.io/CircuitLoop/)  
**Version anglaise :** [README.md](README.md) · **Étude régionale Québec :** [docs/region.html](https://rezvan1990.github.io/CircuitLoop/region.html)

> **Intégrité scientifique et provenance des données :** Ce dépôt sépare strictement les **données gouvernementales et géographiques réelles** (tonnages 2023 du MELCCFP pour les 8 MRC du Bas-Saint-Laurent ; coordonnées WGS84 réelles), le **contexte documenté issu de la littérature vérifiée** (Nord de l'Iran / province du Gilan), les **données synthétiques** (simulation hebdomadaire de 630 lignes de rebuts de cartes électroniques et pôles régionaux hypothétiques) et les **estimations de scénarios** (émissions de transport basées sur les facteurs officiels US EPA 2025 et UK DESNZ 2025). Aucun déploiement industriel réel ni aucune donnée d'usine iranienne n'ont été fabriqués.

---

## 1. Contexte de recherche

La fabrication industrielle génère des flux de matières résiduelles complexes qui relient le génie industriel, l'intelligence artificielle, l'économie circulaire et le développement territorial. Dans l'assemblage électronique — notamment la production de cartes de circuits imprimés (PCB) — les taux de rebut varient selon le volume produit, la complexité des assemblages et les cycles d'entretien préventif des lignes SMT.

Ce cadre de recherche s'appuie sur une expérience industrielle en fabrication électronique, contrôle qualité, planification de la production et inspection industrielle par IA en Iran. Dans les territoires manufacturiers situés hors des grands centres métropolitains, les PME manquent souvent d'un volume critique individuel pour justifier des infrastructures locales de valorisation.

CircuitLoop propose un **cadre méthodologique comparatif applicable à l'international** combinant prévision par apprentissage automatique, programmation linéaire mixte en nombres entiers (MILP), analyse géospatiale SIG et évaluation environnementale :

1. **Est du Québec (Bas-Saint-Laurent, Canada) :** Analyse empirique fondée sur les données officielles 2023 du gouvernement du Québec (MELCCFP) couvrant huit municipalités régionales de comté (MRC).
2. **Nord de l'Iran (Province du Gilan — Rasht, Lahijan, Roudsar) :** **Étude de cas comparative proposée**, appuyée sur la littérature scientifique vérifiée et accompagnée d'un protocole harmonisé de collecte de données sur 52 semaines, en l'absence de séries chronologiques publiques par usine.

---

## 2. Questions de recherche

1. **QR1 (Prévision et explicabilité) :** Quelle précision atteignent les modèles ensemblistes (XGBoost, Gradient Boosting, Random Forest) et la régression Ridge sous validation temporelle glissante sans fuite de données, et comment l'importance par permutation, SHAP et les intervalles conformes quantifient-ils les facteurs explicatifs et l'incertitude ?
2. **QR2 (Optimisation multi-objectifs et équité) :** Comment les coûts fixes de tournée, les plafonds d'émissions de CO₂e et les planchers minimaux de détournement modifient-ils la structure d'un réseau régional dans un modèle MILP ?
3. **QR3 (Inégalités spatiales et transférabilité comparative) :** Comment se répartissent spatialement l'élimination ICI et l'accessibilité aux pôles dans les 8 MRC du Bas-Saint-Laurent, et quel protocole harmonisé permet une comparaison rigoureuse avec la province du Gilan ?

---

## 3. Revue de littérature et lacune identifiée

La littérature montre que l'apprentissage automatique améliore la prévision des déchets par rapport aux moyennes historiques (Abbasi & El Hanandeh, 2016 ; Oguz-Ekim, 2021 ; Sunayana et al., 2021 ; Yang et al., 2021 ; Mudannayake et al., 2022), à condition d'utiliser une validation temporelle rigoureuse (Bergmeir & Benítez, 2012) et une explicabilité non biaisée telle que SHAP (Lundberg & Lee, 2017). Les travaux sur l'économie circulaire et la symbiose industrielle (Geissdoerfer et al., 2017 ; Kirchherr et al., 2017 ; Neves et al., 2020), la logistique inverse MILP multi-objectifs (Alumur et al., 2012 ; Ayvaz et al., 2015 ; Bouchery & Fransoo, 2015 ; Safdar et al., 2020), l'analyse SIG (Brunsdon et al., 1998 ; Yesilnacar et al., 2012) et l'ACV des déchets électroniques et PCB (Rubin et al., 2014 ; Ghodrat et al., 2017 ; He et al., 2024) restent toutefois rarement intégrés dans un même dépôt reproductible reliant régions à données publiques ouvertes et territoires en émergence.

---

## 4. Méthodologie et formulation mathématique

Le pipeline intègre : (i) un banc d'essai de 5 modèles ML avec validation temporelle glissante en 4 plis dans les semaines 1–84 et évaluation sur les semaines 85–104 ; (ii) un modèle MILP résolu par HiGHS (`scipy.optimize.milp`) introduisant les variables binaires d'activation de route $y_{ij} \in \{0, 1\}$, les coûts fixes de tournée $F_{ij}$, les contraintes de capacité $\alpha C_j$, une frontière de Pareto coût–CO₂e par contrainte $\varepsilon$, et un plancher d'équité territoriale ; (iii) une analyse GeoPandas (EPSG:32185 pour le Québec ; EPSG:32639 pour le Gilan) avec cartes interactives Folium ; (iv) une évaluation environnementale fondée sur les facteurs officiels UK DESNZ 2025 et US EPA 2025.

$$
\min_{x, e, y} \; \sum_{i \in I} \sum_{j \in J} \left( c_{ij} x_{ij} + F_{ij} y_{ij} \right) + \sum_{i \in I} c^{\text{ext}} e_i + \lambda \frac{\text{EF}}{1000} \left( \sum_{i \in I} \sum_{j \in J} d_{ij} x_{ij} + \sum_{i \in I} d^{\text{ext}} e_i \right)
$$

sous les contraintes $\sum_{j} x_{ij} + e_i = s_i$, $\sum_{i} x_{ij} \le \alpha C_j$, $x_{ij} \le s_i y_{ij}$ et $y_{ij} = 0$ si $d_{ij} > R$.

> **Précision terminologique :** Pour les modèles de régression par arbres, le critère de séparation est la **réduction de variance (EQM/MSE)** et non l'impureté de Gini (réservée à la classification). Nous rapportons donc l'importance par permutation et les valeurs SHAP.

---

## 5. Résultats expérimentaux vérifiés

### 5.1 Prévision des rebuts (données synthétiques, semaines 85–104, `seed=42`)

| Modèle | MAE CV glissante (kg) | MAE test (kg) | RMSE test (kg) | $R^2$ test | MAPE test (%) |
|---|---:|---:|---:|---:|---:|
| **XGBoost** (meilleur) | **2,4614** | **2,5611** | **3,3581** | **0,8945** | **10,13 %** |
| Gradient Boosting | 2,4679 | 2,6563 | 3,5447 | 0,8824 | 10,37 % |
| Random Forest | 2,6591 | 2,8042 | 3,6033 | 0,8785 | 11,28 % |
| Régression Ridge | 3,6847 | 3,5877 | 4,6990 | 0,7934 | 13,90 % |
| Moyenne historique | 7,1795 | 7,4854 | 9,3814 | 0,1766 | 30,99 % |

- **Explicabilité :** SHAP et l'importance par permutation classent les variables dans le même ordre : `boards` (4,73 kg) > `weeks_since_service` (4,32 kg) > `complex_share` (3,04 kg) > `site_id` (2,09 kg).
- **Incertitude :** Les intervalles de prédiction conformes à 90 % ($\pm 5{,}00$ kg) atteignent **90,0 % de couverture empirique** sur l'ensemble test.

![Comparaison des modèles ML et SHAP](docs/assets/fig1_ml_benchmark_and_shap.png)

### 5.2 Optimisation MILP, frontière de Pareto et équité spatiale

- **Frontière de Pareto coût–CO₂e** ($r = 60$ km, capacité 100 %, coût fixe $F = 20$ CAD/route) : de **4 routes** (**339,22 CAD/sem.**, **1,0820 kg CO₂e**) à **7 routes** (**359,00 CAD/sem.**, **0,3777 kg CO₂e**, soit **-65,1 %** d'émissions de transport pour +19,78 CAD/sem.).
- **Équité sous capacité contrainte** (60 km, 75 %) : l'imposition d'un plancher de détournement de **60 %** par usine abaisse l'indice de Gini de **0,1858** à **0,1060** et élimine toute usine sous-desservie pour un surcoût de **+4,04 CAD/sem.**.

![Frontière de Pareto MILP et équité spatiale](docs/assets/fig3_milp_pareto_fairness.png)

### 5.3 Analyse régionale : Bas-Saint-Laurent (données réelles) & Gilan (étude proposée)

- **Bas-Saint-Laurent (MELCCFP 2023, données réelles) :** Sur **29 816 t** de matières ICI éliminées dans les 8 MRC, **9 399 t (31,52 %)** sont éliminées hors de leur MRC d'origine (4 MRC : La Mitis, Kamouraska, Les Basques, La Matapédia). Indice de Gini d'élimination = **0,2983** (Theil T = **0,1722**) ; distance moyenne au pôle hypothétique le plus proche = **47,34 km** pour les MRC exportatrices contre **25,45 km** pour les MRC disposant d'une élimination locale.
- **Nord de l'Iran (Gilan — étude comparative proposée) :** La littérature vérifiée documente ~1 976 unités industrielles en 2009 (Mohammadnejad, 2009), ~800 t/jour de déchets municipaux à Rasht dont ~500 t/jour à Saravan (Bakhshipour et al., 2021), la contamination par lixiviat à Lahijan (Javahershenas et al., 2020), un modèle LP pour le Gilan (Abedinzadeh & Feyzi, 2026) et 92 unités industrielles actives à Roudsar (Mehr News, avril 2025). Le protocole de collecte harmonisé figure dans [data/metadata/gilan_data_collection_protocol.md](data/metadata/gilan_data_collection_protocol.md).

![Analyse régionale Bas-Saint-Laurent](docs/assets/fig4_quebec_bsl_regional.png)

![Tableau de bord en français](docs/assets/dashboard_fr_overview.png)

---

## 6. Limites, reproductibilité, transparence IA et références

- **Limites :** Séries d'usines synthétiques ; tonnages ICI du Québec agrégés sans distinction des PCB ; absence de séries publiques par usine au Gilan ; facteurs d'émissions par défaut excluant les crédits d'émissions évitées.
- **Reproductibilité :** Exécuter `python scripts/run_all.py`, `ruff check circuitloop.py region.py src/ scripts/ tests/`, `python -m pytest -v` et `node tests/test_dashboard.cjs`.
- **Développement assisté par IA :** La refactorisation logicielle, les tests, les graphiques et l'édition bilingue ont été réalisés avec assistance IA sous supervision humaine ; les 22 références ont été vérifiées en direct via Crossref/OpenAlex/DataCite et tous les résultats proviennent de l'exécution du code source.
- **Références complètes (22 DOI vérifiés) :** Voir [references/references.md](references/references.md), [references/references.bib](references/references.bib) et la section 13 de [README.md](README.md).
