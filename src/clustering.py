"""Clustering experiments for the bank transactions dataset (Section 3).

The workflow:
1. Load the dataset and remove the same columns excluded in regression.
2. Encode TransactionType to {0, 1} and keep TransactionAmount for analysis.
3. Discretize TransactionAmount into quantile-based bands to decide the number of clusters.
4. Repeat 10 times: split 70/30, fit a KMeans pipeline on the training set, predict test clusters,
   and compute Davies-Bouldin and silhouette scores on the test data.
5. Export per-run metrics, their summary, and the discretization scheme.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

CACHE_ROOT = Path("reports") / "cache"
MPLCONFIG_PATH = CACHE_ROOT / "matplotlib"
FONTCONFIG_CACHE_PATH = CACHE_ROOT / "fontconfig"
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_PATH))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
MPLCONFIG_PATH.mkdir(parents=True, exist_ok=True)
FONTCONFIG_CACHE_PATH.mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path("data") / "bank_transactions_data.csv"
REPORTS_DIR = Path("reports")
CLUSTERING_DIR = REPORTS_DIR / "clustering"

TARGET_COLUMN = "TransactionAmount"
TRANSACTION_TYPE_MAPPING = {"Debit": 0, "Credit": 1}

COLUMNS_TO_DROP = [
    "TransactionID",
    "AccountID",
    "TransactionDate",
    "DeviceID",
    "IP Address",
    "MerchantID",
    "PreviousTransactionDate",
]

NUMERIC_FEATURES = [
    "TransactionType",
    "CustomerAge",
    "TransactionDuration",
    "LoginAttempts",
    "AccountBalance",
]

CATEGORICAL_FEATURES = [
    "Location",
    "Channel",
    "CustomerOccupation",
]


@dataclass
class ClusteringConfig:
    quantiles: Tuple[float, float, float] = (0.25, 0.5, 0.75)
    runs: int = 10
    test_size: float = 0.3
    base_random_state: int = 42


def ensure_reports_dir() -> None:
    CLUSTERING_DIR.mkdir(parents=True, exist_ok=True)


def make_one_hot_encoder() -> OneHotEncoder:
    """Return an encoder that outputs dense arrays (compat for multiple sklearn versions)."""
    encoder_kwargs = {"handle_unknown": "ignore"}
    if "sparse_output" in OneHotEncoder.__init__.__code__.co_varnames:
        encoder_kwargs["sparse_output"] = False
    else:  # pragma: no cover
        encoder_kwargs["sparse"] = False
    return OneHotEncoder(**encoder_kwargs)


def build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    # Section 3 – Prétraitement identique à la régression (imputation + scaling + one-hot)
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", make_one_hot_encoder()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)
    # Section 3 – Étape 1 : on retire les mêmes colonnes que pour la régression supervisée
    df = df.drop(columns=COLUMNS_TO_DROP)
    df["TransactionType"] = df["TransactionType"].map(TRANSACTION_TYPE_MAPPING)
    if df["TransactionType"].isna().any():
        raise ValueError("Unexpected TransactionType modalities encountered.")
    return df


def discretize_transaction_amount(
    series: pd.Series, quantiles: Tuple[float, float, float]
) -> Tuple[pd.Series, Dict[str, Tuple[float, float]]]:
    # Section 3 – Étape 2 : discrétisation de TransactionAmount pour définir k
    base_labels = ["Très faible", "Faible", "Moyen", "Élevé"]
    raw_cuts = pd.qcut(series, q=[0.0, *quantiles, 1.0], duplicates="drop")
    n_bins = raw_cuts.cat.categories.size
    labels = base_labels[:n_bins]
    cuts = pd.qcut(series, q=[0.0, *quantiles, 1.0], labels=labels, duplicates="drop")

    intervals = {
        label: (interval.left, interval.right)
        for label, interval in zip(labels, raw_cuts.cat.categories)
    }
    return cuts, intervals


def compute_metrics(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
) -> Tuple[float, float]:
    # Section 3 – Étape 4 : calcul Davies-Bouldin + silhouette sur l'échantillon test
    assigned = pipeline.predict(X_test)
    transformed = pipeline.named_steps["preprocessor"].transform(X_test)

    unique_labels = np.unique(assigned)
    if unique_labels.size < 2:
        return float("nan"), float("nan")

    db_index = davies_bouldin_score(transformed, assigned)
    silhouette = silhouette_score(transformed, assigned)
    return db_index, silhouette


def run_clustering_experiments(config: ClusteringConfig) -> None:
    ensure_reports_dir()
    df = load_dataset()

    amount_bands, intervals = discretize_transaction_amount(
        df[TARGET_COLUMN], quantiles=config.quantiles
    )
    n_clusters = amount_bands.cat.categories.size

    features = df.drop(columns=[TARGET_COLUMN])
    amount_bands = amount_bands.astype(str)

    results = []
    for run_idx in range(config.runs):
        random_state = config.base_random_state + run_idx
        # Section 3 – Étape 3 : splits 70/30 stratifiés sur les bandes de montants
        X_train, X_test, y_train, y_test = train_test_split(
            features,
            amount_bands,
            test_size=config.test_size,
            random_state=random_state,
            shuffle=True,
            stratify=amount_bands,
        )

        preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("clusterer", KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)),
            ]
        )

        pipeline.fit(X_train)
        train_db, train_sil = compute_metrics(pipeline, X_train)
        db_index, silhouette = compute_metrics(pipeline, X_test)

        results.append(
            {
                "run": run_idx + 1,
                "random_state": random_state,
                "train_davies_bouldin": train_db,
                "train_silhouette": train_sil,
                "davies_bouldin": db_index,
                "silhouette": silhouette,
            }
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(CLUSTERING_DIR / "clustering_metrics_runs.csv", index=False)

    summary = {
        "n_clusters": int(n_clusters),
        "amount_band_intervals": intervals,
        "train_davies_bouldin_mean": results_df["train_davies_bouldin"].mean(),
        "train_davies_bouldin_std": results_df["train_davies_bouldin"].std(),
        "train_silhouette_mean": results_df["train_silhouette"].mean(),
        "train_silhouette_std": results_df["train_silhouette"].std(),
        "davies_bouldin_mean": results_df["davies_bouldin"].mean(),
        "davies_bouldin_std": results_df["davies_bouldin"].std(),
        "silhouette_mean": results_df["silhouette"].mean(),
        "silhouette_std": results_df["silhouette"].std(),
    }
    (CLUSTERING_DIR / "clustering_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )

    # Profilage des clusters sur l'ensemble du jeu de données
    full_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("clusterer", KMeans(n_clusters=n_clusters, random_state=config.base_random_state, n_init=10)),
        ]
    )
    full_pipeline.fit(features)
    assigned_full = full_pipeline.predict(features)

    profile_rows = []
    for cluster_label in range(n_clusters):
        mask = assigned_full == cluster_label
        cluster_size = int(mask.sum())
        cluster_features = features.loc[mask]
        cluster_amounts = df.loc[mask, TARGET_COLUMN]

        # Numeric summaries (medians)
        for num_col in NUMERIC_FEATURES:
            if num_col in cluster_features:
                median_value = cluster_features[num_col].median()
                profile_rows.append(
                    {
                        "cluster": cluster_label,
                        "metric": f"median_{num_col}",
                        "value": median_value,
                        "cluster_size": cluster_size,
                    }
                )

        profile_rows.append(
            {
                "cluster": cluster_label,
                "metric": "median_transaction_amount",
                "value": cluster_amounts.median(),
                "cluster_size": cluster_size,
            }
        )

        # Mode + part des variables catégorielles
        for cat_col in CATEGORICAL_FEATURES:
            if cat_col in cluster_features:
                value_counts = cluster_features[cat_col].value_counts(normalize=True)
                if not value_counts.empty:
                    top_cat = value_counts.idxmax()
                    top_share = value_counts.iloc[0]
                    profile_rows.append(
                        {
                            "cluster": cluster_label,
                            "metric": f"top_{cat_col}",
                            "value": f"{top_cat} ({top_share:.2%})",
                            "cluster_size": cluster_size,
                        }
                    )

    if profile_rows:
        profile_df = pd.DataFrame(profile_rows)
        profile_df.to_csv(CLUSTERING_DIR / "cluster_profiles.csv", index=False)


if __name__ == "__main__":
    config = ClusteringConfig()
    run_clustering_experiments(config)
