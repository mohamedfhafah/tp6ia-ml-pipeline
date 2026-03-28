"""Regression pipeline for predicting TransactionAmount.

This script prepares the dataset, runs cross-validation for a depth-5 decision tree,
fits the model on the full data to inspect feature importances, exports the learned tree,
and evaluates k-nearest neighbours on the most discriminative columns.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, List

CACHE_ROOT = Path("reports") / "cache"
MPLCONFIG_PATH = CACHE_ROOT / "matplotlib"
FONTCONFIG_CACHE_PATH = CACHE_ROOT / "fontconfig"
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_PATH))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_ROOT))
MPLCONFIG_PATH.mkdir(parents=True, exist_ok=True)
FONTCONFIG_CACHE_PATH.mkdir(parents=True, exist_ok=True)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import parallel_backend
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.inspection import permutation_importance
from sklearn.impute import SimpleImputer
from sklearn.metrics import make_scorer, mean_squared_error
from sklearn.model_selection import KFold, cross_validate
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor, plot_tree


DATA_PATH = Path("data") / "bank_transactions_data.csv"
REPORTS_DIR = Path("reports")
REGRESSION_DIR = REPORTS_DIR / "regression"
FIGS_DIR = Path("figs")

TARGET_COLUMN = "TransactionAmount"
TRANSACTION_TYPE_MAPPING = {"Debit": 0, "Credit": 1}

# Columns deemed primarily identifiers or leakage-prone for regression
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


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute the root mean squared error."""
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def ensure_directories() -> None:
    REGRESSION_DIR.mkdir(parents=True, exist_ok=True)
    FIGS_DIR.mkdir(parents=True, exist_ok=True)


def load_and_prepare_dataframe() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    # Section 2 – Q2 : suppression des identifiants et colonnes non pertinentes
    df = df.drop(columns=COLUMNS_TO_DROP)

    # Section 2 – Q4 : encodage binaire de TransactionType
    df["TransactionType"] = df["TransactionType"].map(TRANSACTION_TYPE_MAPPING)
    if df["TransactionType"].isna().any():
        missing_modalities = df.loc[df["TransactionType"].isna(), "TransactionType"]
        raise ValueError(f"Unexpected TransactionType modalities encountered: {missing_modalities.unique()}")

    return df


def make_one_hot_encoder() -> OneHotEncoder:
    """Create a dense-output OneHotEncoder compatible with multiple sklearn versions."""
    encoder_kwargs = {"handle_unknown": "ignore"}
    if "sparse_output" in OneHotEncoder.__init__.__code__.co_varnames:
        encoder_kwargs["sparse_output"] = False
    else:  # pragma: no cover - compatibility for older versions
        encoder_kwargs["sparse"] = False
    return OneHotEncoder(**encoder_kwargs)


def build_preprocessor(numeric_features: List[str], categorical_features: List[str]) -> ColumnTransformer:
    """Construct the preprocessing pipeline with imputation and scaling/encoding."""
    # Section 2 – Q5 : imputation + standardisation des variables réelles, one-hot des catégorielles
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
    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_transformer, numeric_features),
            ("categorical", categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def evaluate_decision_tree(df: pd.DataFrame, preprocessor: ColumnTransformer) -> Dict[str, float]:
    """Cross-validate and fit the decision tree regressor."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Section 2 – Q6 : validation croisée d'un arbre de profondeur max 5
    dt_regressor = DecisionTreeRegressor(max_depth=5, random_state=42)

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", dt_regressor),
        ]
    )

    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=42)

    with parallel_backend("threading", n_jobs=-1):
        cv_results = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=-1,
        )

    cv_df = pd.DataFrame(cv_results)
    cv_df["test_mae"] = -cv_df["test_mae"]
    cv_df["test_rmse"] = -cv_df["test_rmse"]
    cv_df.to_csv(REGRESSION_DIR / "decision_tree_cv_folds.csv", index=False)

    metrics_summary = {
        "mae_mean": cv_df["test_mae"].mean(),
        "mae_std": cv_df["test_mae"].std(),
        "rmse_mean": cv_df["test_rmse"].mean(),
        "rmse_std": cv_df["test_rmse"].std(),
        "fit_time_mean": cv_df["fit_time"].mean(),
        "fit_time_std": cv_df["fit_time"].std(),
    }

    (REGRESSION_DIR / "decision_tree_cv_summary.json").write_text(
        json.dumps(metrics_summary, indent=2), encoding="utf-8"
    )

    # Section 2 – Q7 : ajustement final pour importances et visualisation
    pipeline.fit(X, y)

    feature_names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    importances = pipeline.named_steps["regressor"].feature_importances_
    importances_series = pd.Series(importances, index=feature_names)
    importances_series.to_csv(REGRESSION_DIR / "decision_tree_feature_importances.csv", header=["importance"])

    aggregated_importances = aggregate_importances(importances_series)
    aggregated_importances.to_csv(
        REGRESSION_DIR / "decision_tree_feature_importances_aggregated.csv",
        header=["importance"],
    )

    perm = permutation_importance(
        pipeline,
        X,
        y,
        scoring="neg_mean_absolute_error",
        n_repeats=20,
        random_state=42,
    )
    perm_series = pd.Series(perm.importances_mean, index=X.columns)
    perm_series.to_csv(
        REGRESSION_DIR / "decision_tree_permutation_importances.csv",
        header=["importance"],
    )
    aggregate_importances(perm_series).to_csv(
        REGRESSION_DIR / "decision_tree_permutation_importances_aggregated.csv",
        header=["importance"],
    )

    plot_decision_tree(pipeline, feature_names)

    return metrics_summary


def evaluate_baseline(df: pd.DataFrame) -> Dict[str, float]:
    """Evaluate a DummyRegressor baseline (median strategy)."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("regressor", DummyRegressor(strategy="median")),
        ]
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
    }
    with parallel_backend("threading", n_jobs=-1):
        cv_results = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=-1,
        )

    mae_mean = (-cv_results["test_mae"]).mean()
    mae_std = (-cv_results["test_mae"]).std()
    rmse_mean = (-cv_results["test_rmse"]).mean()
    rmse_std = (-cv_results["test_rmse"]).std()

    summary = {
        "mae_mean": mae_mean,
        "mae_std": mae_std,
        "rmse_mean": rmse_mean,
        "rmse_std": rmse_std,
        "fit_time_mean": cv_results["fit_time"].mean(),
        "fit_time_std": cv_results["fit_time"].std(),
    }
    (REGRESSION_DIR / "baseline_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def evaluate_log_decision_tree(df: pd.DataFrame) -> Dict[str, float]:
    """Evaluate a depth-5 decision tree on log-transformed target."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    log_regressor = TransformedTargetRegressor(
        regressor=DecisionTreeRegressor(max_depth=5, random_state=42),
        func=np.log1p,
        inverse_func=np.expm1,
    )
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)),
            ("regressor", log_regressor),
        ]
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
    }
    with parallel_backend("threading", n_jobs=-1):
        cv_results = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=False,
            n_jobs=-1,
        )

    summary = {
        "mae_mean": (-cv_results["test_mae"]).mean(),
        "mae_std": (-cv_results["test_mae"]).std(),
        "rmse_mean": (-cv_results["test_rmse"]).mean(),
        "rmse_std": (-cv_results["test_rmse"]).std(),
        "fit_time_mean": cv_results["fit_time"].mean(),
        "fit_time_std": cv_results["fit_time"].std(),
    }
    (REGRESSION_DIR / "decision_tree_log_cv_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def aggregate_importances(importances: pd.Series) -> pd.Series:
    """Sum importances per original column (before one-hot encoding)."""
    aggregated: Dict[str, float] = {}
    for feature_name, value in importances.items():
        if "__" in feature_name:
            _, remainder = feature_name.split("__", maxsplit=1)
        else:
            remainder = feature_name

        original_column = remainder.split("_", maxsplit=1)[0]
        aggregated[original_column] = aggregated.get(original_column, 0.0) + value

    aggregated_series = pd.Series(aggregated).sort_values(ascending=False)
    return aggregated_series


def plot_decision_tree(pipeline: Pipeline, feature_names: np.ndarray) -> None:
    """Export the trained decision tree as a PNG figure with comfortable spacing."""
    regressor = pipeline.named_steps["regressor"]

    fig, ax = plt.subplots(figsize=(24, 14))
    plot_tree(
        regressor,
        filled=True,
        rounded=True,
        feature_names=feature_names,
        fontsize=10,
        ax=ax,
    )
    fig.tight_layout()
    fig.savefig(FIGS_DIR / "decision_tree_depth5.png", dpi=200)
    plt.close(fig)


def evaluate_knn(
    df: pd.DataFrame,
    top_columns: List[str],
) -> pd.DataFrame:
    """Evaluate KNN regressors over a grid of k using only the most discriminative columns."""
    # Section 2 – Q8 : comparaison k-PPV basé sur les colonnes dominantes
    X = df[top_columns]
    y = df[TARGET_COLUMN]

    selected_numeric = [col for col in top_columns if col in NUMERIC_FEATURES]
    selected_categorical = [col for col in top_columns if col in CATEGORICAL_FEATURES]

    preprocessor = build_preprocessor(selected_numeric, selected_categorical)

    k_values = [1, 3, 5, 7, 9, 11, 15, 21]
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": make_scorer(root_mean_squared_error, greater_is_better=False),
    }

    records = []
    for k in k_values:
        knn_pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("regressor", KNeighborsRegressor(n_neighbors=k, weights="distance", metric="manhattan")),
            ]
        )

        with parallel_backend("threading", n_jobs=-1):
            cv_results = cross_validate(
                knn_pipeline,
                X,
                y,
                cv=cv,
                scoring=scoring,
                return_train_score=False,
                n_jobs=-1,
            )

        mae_scores = -cv_results["test_mae"]
        rmse_scores = -cv_results["test_rmse"]

        records.append(
            {
                "k": k,
                "mae_mean": mae_scores.mean(),
                "mae_std": mae_scores.std(),
                "rmse_mean": rmse_scores.mean(),
                "rmse_std": rmse_scores.std(),
                "fit_time_mean": cv_results["fit_time"].mean(),
                "fit_time_std": cv_results["fit_time"].std(),
            }
        )

    results_df = pd.DataFrame(records)
    results_df.to_csv(REGRESSION_DIR / "knn_cv_results.csv", index=False)
    return results_df


def main() -> None:
    ensure_directories()

    df = load_and_prepare_dataframe()

    baseline_metrics = evaluate_baseline(df)
    log_dt_metrics = evaluate_log_decision_tree(df)

    preprocessor = build_preprocessor(NUMERIC_FEATURES, CATEGORICAL_FEATURES)
    dt_metrics = evaluate_decision_tree(df, preprocessor)

    # Retrieve aggregated importances and determine top columns
    aggregated_importances = pd.read_csv(
        REGRESSION_DIR / "decision_tree_feature_importances_aggregated.csv",
        index_col=0,
    )["importance"]
    top_columns = aggregated_importances.head(3).index.tolist()

    knn_results = evaluate_knn(df, top_columns)

    summary = {
        "baseline_median": baseline_metrics,
        "decision_tree": dt_metrics,
        "decision_tree_log": log_dt_metrics,
        "decision_tree_top_columns": top_columns,
        "knn_best_k": int(
            knn_results.sort_values(by="mae_mean").iloc[0]["k"]
        ),
    }
    (REGRESSION_DIR / "regression_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
