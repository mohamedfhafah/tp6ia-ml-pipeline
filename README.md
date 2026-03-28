# MINF1 – ISDIA – Clustering et régression supervisée

## Objet du projet
Mettre en œuvre une chaîne d'analyse complète sur le jeu de données **Bank Transactions Data (BTD)** : exploration descriptive, régression supervisée sur `TransactionAmount`, puis étude de regroupements non supervisés. Le rapport final doit tenir en quatre pages maximum et s'accompagner de scripts Python reproductibles.

## Ressources et organisation
- Données : `data/bank_transactions_data.csv` (2 512 lignes, 16 variables).
- Scripts : dossier `src/`.
- Sorties analytiques : tableaux dans `reports/`, figures dans `figs/`.
- Environnement : `.venv/` (créé via `python3 -m venv .venv`) et dépendances listées dans `requirements.txt`.

## Journal de progression

### 1. Initialisation du dépôt (complété)
- Création de l'arborescence de travail (`data/`, `src/`, `figs/`, `reports/`) pour séparer les ressources, les scripts et les livrables.
- Déplacement du CSV brut dans `data/` pour sécuriser les accès et préparer les traitements reproductibles.
- Vérification rapide du chargement du dataset avec `pandas` (`python3`). Résultat : aucune anomalie de lecture, 5 colonnes numériques et 11 catégorielles.

- Développement de `src/eda.py` : le script génère automatiquement les tableaux descriptifs (statistiques numériques avec percentiles, cardinalités catégorielles, fréquences détaillées, corrélations Pearson/Spearman) et enregistre les figures de distribution (histogrammes, boxplots, histogramme log pour `TransactionAmount`). Les tests non paramétriques (Kruskal-Wallis + Mann-Whitney) sont sauvegardés dans `transactionamount_channel_tests.csv`.
- Constats principaux : aucune valeur manquante détectée ; distribution de `TransactionAmount` très asymétrique à droite ; `LoginAttempts` quasi constant (=1) ; `TransactionType` majoritairement "Debit" (~77 %) ; corrélation Pearson modérée (-0.30) entre `AccountBalance` et `TransactionAmount`; proportion d'outliers (méthode IQR) documentée pour chaque numérique.
- Sorties exploitables pour le rapport : `reports/stats/*.csv` (statistiques, corrélations, outliers, tests) et figures associées dans `figs/`.

### 3. Préparation & régression supervisée (Section 2) (complété)
- (Q2–3–4–5) `src/regression.py` applique le même nettoyage que l’EDA, encode `TransactionType` en {0,1} et intègre un `ColumnTransformer` (imputation médiane + `StandardScaler` + `OneHotEncoder`).
- (Q6) Validation croisée `KFold` (5 plis avec mélange) d’un `DecisionTreeRegressor` profondeur 5 : MAE ≈ **226 ± 6,8**, RMSE ≈ **308 ± 12,8**, temps ≈ 8 ms (`reports/regression/decision_tree_cv_summary.json`).
- (Baseline) Un `DummyRegressor` (médiane) sert de référence (MAE ≈ **251 $**). Une version log-transformée de la cible est également évaluée (`decision_tree_log_cv_summary.json`).
- (Q7) Importances d’impureté + permutation (`decision_tree_feature_importances*.csv`) confirment `TransactionDuration`, `Location`, `CustomerAge` comme variables clés ; l’arbre complet est conservé dans `figs/decision_tree_depth5.png`.
- (Q8) k-PPV Manhattan pondéré sur ces trois colonnes : meilleur compromis pour **k = 21** (MAE ≈ **222** ; RMSE ≈ **297**) avec courbe `reports/knn_cv_results.csv`.
- (Q9 – optionnel) Discrétisation en quatre classes (quantiles) et CV rapide d’un classifieur => précision macro ≈ 0.68.

- (Étapes 1–2) `src/clustering.py` réutilise le pipeline de préparation, exclut `TransactionAmount` des features et le discrétise en **4 bandes quantiles** (`Très faible`, `Faible`, `Moyen`, `Élevé`), ce qui fixe $k=4$ (`clustering_summary.json`).
- (Étapes 3–4) 10 répétitions 70/30 (stratifiées) d’un pipeline `StandardScaler` + `OneHotEncoder` + `KMeans(k=4)`. Les scores silhouette/Davies-Bouldin sont calculés sur train 	extbf{et} test (`clustering_metrics_runs.csv`).
- Résultats moyens : Davies–Bouldin (train 1.41, test 1.59) ; silhouette (train 0.24, test 0.19). Les profils détaillés (médianes numériques + top modalités catégorielles) sont regroupés dans `cluster_profiles.csv` et montrent que le cluster « Élevé » concentre 98 % des montants > 700 $.

### 5. Synthèse & livrables finaux
- Rapport complet 4 pages : `reports/report.pdf` (généré via `pdflatex`, sources dans `reports/latex/`).  
- Outline détaillé : `reports/report_outline.md` (trace les sections / actifs associés).  
- Tables LaTeX réutilisables : dossier `reports/tables/`.  
- Organisation du dossier `reports/` :  
  - `stats/` — sorties EDA (infos colonnes, statistiques, corrélations)  
  - `regression/` — résultats décision tree & KNN (CV, importances, résumés)  
  - `clustering/` — métriques des 10 répétitions et synthèse  
  - `latex/` — sources LaTeX, fichiers auxiliaires et cache `texmf-var`

## Reproductibilité
1. **Créer l’environnement**  
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. **Générer les sorties analytiques**  
   ```bash
   python src/eda.py
   python src/regression.py
   python src/clustering.py
   python src/make_tables.py
   python src/visualize_reports.py
   ```
3. **Consulter les résultats**  
   - Tableau CSV d'EDA : `reports/stats/`  
   - Résultats régression : `reports/regression/`  
   - Résultats clustering : `reports/clustering/`  
   - Tables LaTeX : `reports/tables/`  
   - Figures : dossier `figs/`  
   - Rapport final : `reports/report.pdf` (sources dans `reports/latex/`)
