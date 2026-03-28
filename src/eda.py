"""Exploratory data analysis for the bank transactions dataset.

This script loads the CSV dataset, computes descriptive statistics,
saves tabular summaries into the reports/ directory, and exports
figures of the main distributions into figs/.
"""

from __future__ import annotations

import io
import os
from itertools import combinations
from pathlib import Path
from typing import Iterable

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
from scipy import stats


DATA_PATH = Path("data") / "bank_transactions_data.csv"
REPORTS_DIR = Path("reports")
STATS_DIR = REPORTS_DIR / "stats"
FIGS_DIR = Path("figs")


def ensure_directories(paths: Iterable[Path]) -> None:
    """Create the directories if they do not already exist."""
    for directory in paths:
        directory.mkdir(parents=True, exist_ok=True)


def save_stats_dataframe(df: pd.DataFrame, filename: str) -> None:
    """Save an EDA dataframe to the dedicated stats directory."""
    output_path = STATS_DIR / filename
    df.to_csv(output_path, index=True)


def run_eda() -> None:
    ensure_directories([REPORTS_DIR, STATS_DIR, FIGS_DIR])

    df = pd.read_csv(DATA_PATH)

    # Section 1 – Questions sur types/NA : info détaillée du DataFrame
    buffer = io.StringIO()
    df.info(buf=buffer)
    (STATS_DIR / "dataframe_info.txt").write_text(buffer.getvalue(), encoding="utf-8")

    # Section 1 – Taille et liste des colonnes
    summary_text = [
        f"Shape: {df.shape}",
        f"Columns: {', '.join(df.columns)}",
    ]
    (STATS_DIR / "dataset_overview.txt").write_text("\n".join(summary_text), encoding="utf-8")

    # Section 1 – Statistiques descriptives des variables numériques
    numeric_df = df.select_dtypes(include=np.number)
    save_stats_dataframe(
        numeric_df.describe(percentiles=[0.01, 0.05, 0.5, 0.95, 0.99]).transpose(),
        "numeric_describe.csv",
    )

    # Section 1 – Détection des valeurs manquantes
    missing_counts = df.isna().sum().rename("missing_count")
    missing_ratio = (missing_counts / len(df)).rename("missing_ratio")
    save_stats_dataframe(pd.concat([missing_counts, missing_ratio], axis=1), "missing_values.csv")

    # Section 1 – Cardinalités et modalités principales des variables catégorielles
    categorical_cols = df.select_dtypes(include=["object"]).columns
    cat_summary_rows = []
    for col in categorical_cols:
        value_counts = df[col].value_counts(dropna=False)
        top_values = "; ".join(
            f"{idx}: {count}" for idx, count in value_counts.head(10).items()
        )
        cat_summary_rows.append(
            {
                "column": col,
                "cardinality": value_counts.size,
                "top_values": top_values,
            }
        )
    cat_summary = pd.DataFrame(cat_summary_rows)
    save_stats_dataframe(cat_summary.set_index("column"), "categorical_summary.csv")

    # Section 1 – Fréquences détaillées pour les variables catégorielles
    freq_records = []
    total = len(df)
    for col in categorical_cols:
        value_counts = df[col].value_counts(dropna=False)
        cum_pct = 0.0
        for category, count in value_counts.items():
            pct = count / total
            cum_pct += pct
            freq_records.append(
                {
                    "column": col,
                    "category": category,
                    "count": count,
                    "percentage": pct,
                    "cumulative_percentage": cum_pct,
                }
            )
    categorical_freq_df = pd.DataFrame(freq_records)
    save_stats_dataframe(categorical_freq_df.set_index(["column", "category"]), "categorical_frequencies.csv")

    # Section 1 – Corrélations entre variables numériques (Pearson & Spearman)
    corr = numeric_df.corr()
    save_stats_dataframe(corr, "numeric_correlations.csv")
    spearman_corr = numeric_df.corr(method="spearman")
    save_stats_dataframe(spearman_corr, "numeric_correlations_spearman.csv")

    # Section 1 – Analyse des valeurs aberrantes (IQR)
    outlier_rows = []
    for col in numeric_df.columns:
        q1 = numeric_df[col].quantile(0.25)
        q3 = numeric_df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        mask = (numeric_df[col] < lower) | (numeric_df[col] > upper)
        outlier_rows.append(
            {
                "variable": col,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "lower_bound": lower,
                "upper_bound": upper,
                "outlier_count": mask.sum(),
                "outlier_percentage": mask.mean(),
            }
        )
    outlier_df = pd.DataFrame(outlier_rows)
    save_stats_dataframe(outlier_df.set_index("variable"), "numeric_outliers_iqr.csv")

    # Section 1 – Tests non paramétriques pour TransactionAmount par Channel
    if "Channel" in df.columns and "TransactionAmount" in df.columns:
        channel_results = []
        channel_groups = []
        labels = []
        for channel, group in df.groupby("Channel")["TransactionAmount"]:
            labels.append(channel)
            channel_groups.append(group.values)
        if len(channel_groups) >= 2:
            h_stat, p_value = stats.kruskal(*channel_groups)
            channel_results.append(
                {
                    "comparison": "Kruskal-Wallis overall",
                    "statistic": h_stat,
                    "p_value": p_value,
                    "p_value_bonferroni": np.nan,
                }
            )
            # Pairwise Mann-Whitney with Bonferroni correction
            pair_count = len(channel_groups) * (len(channel_groups) - 1) / 2
            for (i, label_i), (j, label_j) in combinations(enumerate(labels), 2):
                u_stat, p_pair = stats.mannwhitneyu(
                    channel_groups[i], channel_groups[j], alternative="two-sided"
                )
                p_adj = min(p_pair * pair_count, 1.0)
                channel_results.append(
                    {
                        "comparison": f"{label_i} vs {label_j}",
                        "statistic": u_stat,
                        "p_value": p_pair,
                        "p_value_bonferroni": p_adj,
                    }
                )
        if channel_results:
            channel_df = pd.DataFrame(channel_results)
            save_stats_dataframe(channel_df.set_index("comparison"), "transactionamount_channel_tests.csv")

    # Section 1 – Distributions et régularités visuelles
    for col in numeric_df.columns:
        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(10, 4))
        axes[0].hist(df[col].dropna(), bins=30, color="#2a9d8f", edgecolor="black")
        axes[0].set_title(f"{col} - Histogram")
        axes[0].set_xlabel(col)
        axes[0].set_ylabel("Fréquence")
        axes[1].boxplot(df[col].dropna(), vert=True, patch_artist=True)
        axes[1].set_title(f"{col} - Boxplot")
        axes[1].set_ylabel(col)
        plt.tight_layout()
        fig.savefig(FIGS_DIR / f"{col.lower()}_distribution.png", dpi=200)
        plt.close(fig)

    # Highlight skewed distribution for TransactionAmount using log scale AND histogram pair
    if "TransactionAmount" in numeric_df.columns:
        fig, axes = plt.subplots(nrows=1, ncols=2, figsize=(12, 4))
        axes[0].hist(df["TransactionAmount"].dropna(), bins=30, color="#264653", edgecolor="black")
        axes[0].set_title("TransactionAmount - Histogram")
        axes[0].set_xlabel("TransactionAmount")
        axes[0].set_ylabel("Fréquence")
        axes[1].hist(
            df["TransactionAmount"].dropna(),
            bins=30,
            color="#e76f51",
            edgecolor="black",
            log=True,
        )
        axes[1].set_title("TransactionAmount - Histogram (log scale)")
        axes[1].set_xlabel("TransactionAmount")
        axes[1].set_ylabel("Fréquence (log)")
        plt.tight_layout()
        fig.savefig(FIGS_DIR / "transactionamount_hist_pair.png", dpi=200)
        plt.close(fig)


if __name__ == "__main__":
    run_eda()
