"""Create meaningful figures from the CSV summaries generated in the project.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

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
import seaborn as sns


REPORTS_DIR = Path("reports")
STATS_DIR = REPORTS_DIR / "stats"
REGRESSION_DIR = REPORTS_DIR / "regression"
CLUSTERING_DIR = REPORTS_DIR / "clustering"
FIGS_ROOT = Path("figs") / "reports"
FIGS_ROOT.mkdir(parents=True, exist_ok=True)


def numeric_describe_plot() -> None:
    """Section 1 – Visualisation complémentaire des statistiques numériques."""
    path = STATS_DIR / "numeric_describe.csv"
    if not path.exists():
        return

    df = pd.read_csv(path, index_col=0)
    stats = df[["mean", "std"]].rename(columns={"mean": "Moyenne", "std": "Écart-type"})

    ax = stats.plot(kind="bar", figsize=(10, 5))
    ax.set_title("Statistiques numériques – moyennes et écarts-types")
    ax.set_xlabel("Variable")
    ax.set_ylabel("Valeur")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "numeric_stats_bar.png", dpi=200)
    plt.close()


def missing_values_plot() -> None:
    """Section 1 – Visualise le nombre de valeurs manquantes par colonne."""
    path = STATS_DIR / "missing_values.csv"
    if not path.exists():
        return

    df = pd.read_csv(path, index_col=0)
    ax = df["missing_count"].plot(kind="bar", figsize=(10, 4))
    ax.set_title("Valeurs manquantes par colonne")
    ax.set_xlabel("Colonne")
    ax.set_ylabel("Nombre de valeurs manquantes")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "missing_values_bar.png", dpi=200)
    plt.close()


def categorical_cardinality_plot() -> None:
    """Section 1 – Cardinalités des variables catégorielles."""
    path = STATS_DIR / "categorical_summary.csv"
    if not path.exists():
        return

    df = pd.read_csv(path)
    df = df.sort_values("cardinality", ascending=False)
    ax = sns.barplot(
        data=df,
        x="column",
        y="cardinality",
        hue="column",
        palette="viridis",
        legend=False,
    )
    ax.set_title("Cardinalité des variables catégorielles")
    ax.set_xlabel("Colonne")
    ax.set_ylabel("Nombre de modalités")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "categorical_cardinality_bar.png", dpi=200)
    plt.close()


def transaction_amount_boxplots() -> None:
    """Section 1 – Distribution de TransactionAmount par canal et type."""
    dataset_path = Path("data") / "bank_transactions_data.csv"
    if not dataset_path.exists():
        return

    df = pd.read_csv(dataset_path)
    plt.figure(figsize=(10, 4))
    sns.boxplot(data=df, x="Channel", y="TransactionAmount")
    plt.title("Distribution de TransactionAmount par Channel")
    plt.xlabel("Channel")
    plt.ylabel("TransactionAmount")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "transaction_amount_by_channel.png", dpi=200)
    plt.close()

    plt.figure(figsize=(6, 4))
    sns.boxplot(data=df, x="TransactionType", y="TransactionAmount")
    plt.title("Distribution de TransactionAmount par TransactionType")
    plt.xlabel("TransactionType")
    plt.ylabel("TransactionAmount")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "transaction_amount_by_type.png", dpi=200)
    plt.close()


def correlation_heatmap() -> None:
    """Section 1 – Carte de chaleur des corrélations numériques."""
    path = STATS_DIR / "numeric_correlations.csv"
    if not path.exists():
        return

    df = pd.read_csv(path, index_col=0)
    plt.figure(figsize=(6, 5))
    sns.heatmap(df, annot=True, cmap="coolwarm", fmt=".2f", square=True)
    plt.title("Corrélations (variables numériques)")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "numeric_correlations_heatmap.png", dpi=200)
    plt.close()


def spearman_heatmap() -> None:
    """Section 1 – Carte de chaleur des corrélations de Spearman."""
    path = STATS_DIR / "numeric_correlations_spearman.csv"
    if not path.exists():
        return

    df = pd.read_csv(path, index_col=0)
    plt.figure(figsize=(6, 5))
    sns.heatmap(df, annot=True, cmap="BrBG", fmt=".2f", square=True)
    plt.title("Corrélations de Spearman (variables numériques)")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "numeric_correlations_spearman_heatmap.png", dpi=200)
    plt.close()


def numeric_outliers_plot() -> None:
    """Section 1 – Pourcentage d'outliers par variable numérique (IQR)."""
    path = STATS_DIR / "numeric_outliers_iqr.csv"
    if not path.exists():
        return

    df = pd.read_csv(path, index_col=0)
    ax = df["outlier_percentage"].plot(kind="bar", figsize=(10, 4), color="#f4a261")
    ax.set_title("Pourcentage d'observations hors IQR (1.5×)")
    ax.set_xlabel("Variable")
    ax.set_ylabel("Proportion d'outliers")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "numeric_outliers_bar.png", dpi=200)
    plt.close()


def decision_tree_importances_plot() -> None:
    """Section 2 – Importances agrégées de l'arbre de décision (Q7)."""
    path = REGRESSION_DIR / "decision_tree_feature_importances_aggregated.csv"
    if not path.exists():
        return

    df = pd.read_csv(path, index_col=0)
    ax = df["importance"].plot(kind="barh", figsize=(8, 4))
    ax.set_title("Importances agrégées – Arbre de décision")
    ax.set_xlabel("Importance")
    ax.set_ylabel("Variable")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "decision_tree_feature_importances.png", dpi=200)
    plt.close()


def decision_tree_cv_plot() -> None:
    """Section 2 – Performances MAE/RMSE sur les 5 plis (Q6)."""
    path = REGRESSION_DIR / "decision_tree_cv_folds.csv"
    if not path.exists():
        return

    df = pd.read_csv(path)
    plt.figure(figsize=(8, 4))
    plt.plot(range(1, len(df) + 1), df["test_mae"], marker="o", label="MAE")
    plt.plot(range(1, len(df) + 1), df["test_rmse"], marker="s", label="RMSE")
    plt.title("Arbre de décision – erreurs par pli (validation croisée)")
    plt.xlabel("Pli")
    plt.ylabel("Erreur")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "decision_tree_cv_folds.png", dpi=200)
    plt.close()


def regression_model_comparison_plot() -> None:
    """Compare baseline, arbre standard et arbre log-transformé."""
    paths = {
        "Baseline (médiane)": REGRESSION_DIR / "baseline_summary.json",
        "Arbre": REGRESSION_DIR / "decision_tree_cv_summary.json",
        "Arbre log": REGRESSION_DIR / "decision_tree_log_cv_summary.json",
    }
    records = []
    for label, path in paths.items():
        if not path.exists():
            return
    for label, path in paths.items():
        metrics = json.loads(path.read_text())
        records.append({"modèle": label, "MAE": metrics["mae_mean"], "RMSE": metrics["rmse_mean"]})

    df = pd.DataFrame(records)
    df_melt = df.melt(id_vars="modèle", value_vars=["MAE", "RMSE"], var_name="métrique", value_name="valeur")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=df_melt, x="modèle", y="valeur", hue="métrique", palette="Set2")
    plt.title("Comparaison des modèles (MAE / RMSE)")
    plt.ylabel("Erreur moyenne")
    plt.xlabel("")
    plt.legend(title="Métrique")
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "regression_model_comparison.png", dpi=200)
    plt.close()


def knn_results_plot() -> None:
    """Section 2 – Courbe MAE/RMSE en fonction de k (Q8)."""
    path = REGRESSION_DIR / "knn_cv_results.csv"
    if not path.exists():
        return

    df = pd.read_csv(path)
    plt.figure(figsize=(8, 4))
    plt.plot(df["k"], df["mae_mean"], marker="o", label="MAE")
    plt.plot(df["k"], df["rmse_mean"], marker="s", label="RMSE")
    plt.title("k-PPV – MAE/RMSE moyens en fonction de k")
    plt.xlabel("k")
    plt.ylabel("Erreur moyenne")
    plt.xticks(df["k"])
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "knn_cv_results.png", dpi=200)
    plt.close()


def clustering_metrics_plot() -> None:
    """Section 3 – Scores Davies-Bouldin et silhouette sur 10 répétitions."""
    path = CLUSTERING_DIR / "clustering_metrics_runs.csv"
    if not path.exists():
        return

    df = pd.read_csv(path)
    plt.figure(figsize=(8, 4))
    plt.plot(df["run"], df["train_davies_bouldin"], marker="o", label="Davies-Bouldin (train)")
    plt.plot(df["run"], df["davies_bouldin"], marker="o", linestyle="--", label="Davies-Bouldin (test)")
    plt.plot(df["run"], df["train_silhouette"], marker="s", label="Silhouette (train)")
    plt.plot(df["run"], df["silhouette"], marker="s", linestyle="--", label="Silhouette (test)")
    plt.title("Scores de clustering par répétition (train/test)")
    plt.xlabel("Répétition")
    plt.ylabel("Score")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(FIGS_ROOT / "clustering_metrics_runs.png", dpi=200)
    plt.close()


def main() -> None:
    numeric_describe_plot()
    missing_values_plot()
    categorical_cardinality_plot()
    transaction_amount_boxplots()
    correlation_heatmap()
    spearman_heatmap()
    numeric_outliers_plot()
    decision_tree_importances_plot()
    decision_tree_cv_plot()
    regression_model_comparison_plot()
    knn_results_plot()
    clustering_metrics_plot()


if __name__ == "__main__":
    main()
