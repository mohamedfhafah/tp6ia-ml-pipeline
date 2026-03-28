"""Generate LaTeX tables for the BTD report.

Reads the datasets and model artefacts already produced, then writes
nicely formatted LaTeX tables (booktabs) into reports/tables/.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

REPORTS_DIR = Path("reports")
STATS_DIR = REPORTS_DIR / "stats"
REGRESSION_DIR = REPORTS_DIR / "regression"
CLUSTERING_DIR = REPORTS_DIR / "clustering"
TABLES_DIR = REPORTS_DIR / "tables"


def format_value(value: object) -> str:
    if isinstance(value, float):
        if float(value).is_integer() and abs(value) >= 1:
            return f"{int(value)}"
        return f"{value:,.2f}".replace(",", " ")
    text = str(value)
    replacements = {
        "_": r"\_",
        "%": r"\%",
        "&": r"\&",
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    return text


def write_table(
    headers: list[str],
    rows: list[list[object]],
    filename: str,
    caption: str,
    label: str,
    column_format: str,
) -> None:
    """Write a LaTeX table with booktabs formatting."""
    TABLES_DIR.mkdir(parents=True, exist_ok=True)

    lines: list[str] = [
        r"\begin{table}[H]",
        r"\centering",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        f"\\begin{{tabular}}{{{column_format}}}",
        r"\toprule",
        " & ".join(headers) + r" \\",
        r"\midrule",
    ]

    for row in rows:
        formatted = [format_value(cell) for cell in row]
        lines.append(" & ".join(formatted) + r" \\")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (TABLES_DIR / filename).write_text("\n".join(lines), encoding="utf-8")


def build_numeric_stats() -> None:
    df = pd.read_csv(STATS_DIR / "numeric_describe.csv", index_col=0)
    df = df.loc[
        :, ["mean", "std", "min", "50%", "95%", "max"]
    ].rename(
        columns={
            "mean": "Moyenne",
            "std": "Écart-type",
            "min": "Min",
            "50%": "Médiane",
            "95%": "P95",
            "max": "Max",
        }
    )
    rows = [[index, *df.loc[index].tolist()] for index in df.index]
    write_table(
        ["Variable", *df.columns.to_list()],
        rows,
        "table_numeric_stats.tex",
        "Statistiques descriptives des variables numériques",
        "tab:numeric_stats",
        "lrrrrrr",
    )


def build_missing_values() -> None:
    df = pd.read_csv(STATS_DIR / "missing_values.csv", index_col=0)
    df = df.rename(columns={"missing_count": "Nombre manquant", "missing_ratio": "Proportion"})
    rows = [[index, df.loc[index, "Nombre manquant"], df.loc[index, "Proportion"]] for index in df.index]
    write_table(
        ["Colonne", "Nombre manquant", "Proportion"],
        rows,
        "table_missing_values.tex",
        "Valeurs manquantes par colonne",
        "tab:missing_values",
        "lrr",
    )


def build_categorical_summary() -> None:
    df = pd.read_csv(STATS_DIR / "categorical_summary.csv")
    df = df.rename(columns={"column": "Colonne", "cardinality": "Cardinalité", "top_values": "Top modalités"})
    rows = df.values.tolist()
    write_table(
        ["Colonne", "Cardinalité", "Top modalités (≤10)"],
        rows,
        "table_categorical_summary.tex",
        "Résumé des variables catégorielles",
        "tab:categorical_summary",
        "llp{8cm}",
    )


def build_numeric_outliers() -> None:
    df = pd.read_csv(STATS_DIR / "numeric_outliers_iqr.csv", index_col=0)
    df = df.rename(
        columns={
            "q1": "Q1",
            "q3": "Q3",
            "iqr": "IQR",
            "lower_bound": "Borne inf.",
            "upper_bound": "Borne sup.",
            "outlier_count": "Nb. outliers",
            "outlier_percentage": "Proportion",
        }
    )
    rows = [[index, *df.loc[index].tolist()] for index in df.index]
    write_table(
        ["Variable", "Q1", "Q3", "IQR", "Borne inf.", "Borne sup.", "Nb. outliers", "Proportion"],
        rows,
        "table_numeric_outliers.tex",
        "Analyse IQR des valeurs atypiques (variables numériques)",
        "tab:numeric_outliers",
        "lrrrrrrr",
    )


def build_decision_tree_summary() -> None:
    paths = {
        "Baseline (médiane)": REGRESSION_DIR / "baseline_summary.json",
        "Arbre": REGRESSION_DIR / "decision_tree_cv_summary.json",
        "Arbre log": REGRESSION_DIR / "decision_tree_log_cv_summary.json",
    }
    records = []
    for label, path in paths.items():
        if not path.exists():
            return
        summary = json.loads(path.read_text())
        records.append(
            [
                label,
                summary["mae_mean"],
                summary["mae_std"],
                summary["rmse_mean"],
                summary["rmse_std"],
                summary["fit_time_mean"],
            ]
        )

    headers = ["Modèle", "MAE", "MAE ±", "RMSE", "RMSE ±", "Temps (s)"]
    column_format = "lrrrrr"
    write_table(
        headers,
        records,
        "table_dt_cv.tex",
        "Comparaison des modèles de régression (validation croisée 5-plis)",
        "tab:dt_cv",
        column_format,
    )


def build_decision_tree_folds() -> None:
    df = pd.read_csv(REGRESSION_DIR / "decision_tree_cv_folds.csv")
    rows = []
    for idx, row in df.iterrows():
        rows.append(
            [
                idx + 1,
                row["test_mae"],
                row["test_rmse"],
                row["fit_time"],
                row["score_time"],
            ]
        )
    write_table(
        ["Pli", "MAE (test)", "RMSE (test)", "Temps fit (s)", "Temps score (s)"],
        rows,
        "table_dt_folds.tex",
        "Détails des plis CV pour le DecisionTreeRegressor",
        "tab:dt_folds",
        "lrrrr",
    )


def build_feature_importances() -> None:
    df = pd.read_csv(REGRESSION_DIR / "decision_tree_feature_importances_aggregated.csv", index_col=0)
    df = df.sort_values("importance", ascending=False)
    rows = [[index, df.loc[index, "importance"]] for index in df.index]
    write_table(
        ["Variable", "Importance"],
        rows,
        "table_importances.tex",
        "Importances agrégées des attributs (arbre de décision)",
        "tab:importances",
        "lr",
    )


def build_permutation_importances() -> None:
    df = pd.read_csv(REGRESSION_DIR / "decision_tree_permutation_importances_aggregated.csv", index_col=0)
    df = df.sort_values("importance", ascending=False)
    rows = [[index, df.loc[index, "importance"]] for index in df.index]
    write_table(
        ["Variable", "Importance (permutation)"],
        rows,
        "table_permutation_importances.tex",
        "Importances permutationnelles agrégées (arbre de décision)",
        "tab:permutation_importances",
        "lr",
    )


def build_knn_results() -> None:
    df = pd.read_csv(REGRESSION_DIR / "knn_cv_results.csv")
    df = df[["k", "mae_mean", "rmse_mean"]].rename(columns={"mae_mean": "MAE", "rmse_mean": "RMSE"})
    rows = df.values.tolist()
    write_table(
        ["k", "MAE", "RMSE"],
        rows,
        "table_knn.tex",
        "Performances du k-PPV selon $k$ (moyenne CV)",
        "tab:knn",
        "lrr",
    )


def build_amount_bands() -> None:
    summary = json.loads((CLUSTERING_DIR / "clustering_summary.json").read_text())
    intervals = summary["amount_band_intervals"]
    rows = [[label, bounds[0], bounds[1]] for label, bounds in intervals.items()]
    write_table(
        ["Classe de montant", "Borne inf.", "Borne sup."],
        rows,
        "table_amount_bands.tex",
        "Discrétisation de TransactionAmount (quantiles)",
        "tab:amount_bands",
        "lrr",
    )


def build_clustering_scores() -> None:
    df = pd.read_csv(CLUSTERING_DIR / "clustering_metrics_runs.csv")
    summary = df[["davies_bouldin", "silhouette"]].agg(["mean", "std"])
    rows = [
        ["Moyenne", summary.loc["mean", "davies_bouldin"], summary.loc["mean", "silhouette"]],
        ["Écart-type", summary.loc["std", "davies_bouldin"], summary.loc["std", "silhouette"]],
    ]
    write_table(
        ["Statistique", "Davies-Bouldin", "Silhouette"],
        rows,
        "table_clustering.tex",
        "Scores moyens du clustering (10 répétitions, test)",
        "tab:clustering_scores",
        "lrr",
    )


def build_clustering_runs() -> None:
    df = pd.read_csv(CLUSTERING_DIR / "clustering_metrics_runs.csv")
    rows = df[
        [
            "run",
            "train_davies_bouldin",
            "train_silhouette",
            "davies_bouldin",
            "silhouette",
        ]
    ].values.tolist()
    write_table(
        ["Run", "DB (train)", "Silhouette (train)", "DB (test)", "Silhouette (test)"],
        rows,
        "table_clustering_runs.tex",
        "Scores de clustering par répétition (train/test)",
        "tab:clustering_runs",
        "lrrrr",
    )


def main() -> None:
    build_numeric_stats()
    build_missing_values()
    build_categorical_summary()
    build_numeric_outliers()
    build_decision_tree_summary()
    build_decision_tree_folds()
    build_feature_importances()
    build_permutation_importances()
    build_knn_results()
    build_amount_bands()
    build_clustering_scores()
    build_clustering_runs()


if __name__ == "__main__":
    main()
