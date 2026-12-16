"""Cohort and evaluation pages backed by the project's saved results."""

from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.metrics import roc_auc_score


RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"
SUPERVISED_EXPORTS = {
    "UNI2-h": "model1_baseline",
    "ResNet50": "model2_resnet",
}
CLUSTER_EXPORTS = {
    "UNI2-h": "uni2h_kmeans_summary.csv",
    "ResNet50": "resnet_kmeans_summary.csv",
}
FOLD_METRICS = {"auc": "Slide ROC AUC", "balanced_acc": "Slide balanced accuracy"}


def read_result_csv(filename, required_columns):
    """Keep missing or unreadable local exports from blocking other pages."""
    try:
        frame = pd.read_csv(RESULTS_DIR / filename)
    except FileNotFoundError:
        st.warning(f"Missing `results/{filename}`. Add the saved CSV to see these results.")
        return None
    except (OSError, ValueError):
        st.warning(f"Could not read `results/{filename}`. Check that it is a valid CSV.")
        return None

    missing_columns = set(required_columns) - set(frame.columns)
    if frame.empty or missing_columns:
        detail = (
            f"Missing columns: {', '.join(sorted(missing_columns))}."
            if missing_columns else "The export has no rows."
        )
        st.warning(f"Cannot use `results/{filename}`. {detail}")
        return None
    return frame


def render_overview():
    st.header("Overview")
    st.write(
        "Can pathology images of lung adenocarcinoma help distinguish patients who died "
        "before 24 months from patients known to have reached 24 months?"
    )
    with st.container(border=True):
        st.markdown(
            "**From image to score:** Patches → pretrained feature extractor → "
            "average the tissue patch features → one slide vector → logistic regression score"
        )
        st.caption(
            "The encoders are frozen. Both pipelines use tissue-patch mean pooling and "
            "the same classifier family: logistic regression."
        )

    st.subheader("How the two-year outcome is labeled")
    st.markdown(
        "- **1 — Death before 24 months:** A death was recorded strictly before month 24.\n"
        "- **0 — Reached 24 months:** The patient was observed for at least 24 months, "
        "including deaths at or after month 24.\n"
        "- **Unknown:** The patient was last observed before 24 months with no recorded death. "
        "These patients are excluded from supervised evaluation."
    )

    st.subheader("Matched study cohort")
    for column, (label, count) in zip(st.columns(4), [
        ("Matched slides", 511),
        ("Matched patients", 445),
        ("Patients with known labels", 287),
        ("Patients with unknown labels", 158),
    ]):
        column.metric(label, count)
    st.caption(
        "Counts are from the verified dataset manifest. A patient may contribute multiple slides. "
        "The 287 patients with known labels contributed 346 slides to supervised evaluation."
    )


def read_fold_metrics(filename):
    frame = read_result_csv(filename, ("fold", "best_C", *FOLD_METRICS, "n_test", "n_pos"))
    if frame is None:
        return None
    frame = frame.apply(pd.to_numeric, errors="coerce")
    if (
        len(frame) != 5
        or set(frame["fold"]) != set(range(5))
        or not all(frame[metric].between(0, 1).all() for metric in FOLD_METRICS)
        or frame[["best_C", "n_test", "n_pos"]].isna().any().any()
    ):
        st.warning(f"Cannot use `results/{filename}`. Expected one valid row for each of folds 0–4.")
        return None
    return frame.sort_values("fold")


def pooled_patient_auc(filename):
    frame = read_result_csv(filename, ("slide_id", "Patient ID", "y_true", "y_prob", "fold"))
    if frame is None:
        return None
    by_patient = frame.groupby("Patient ID")
    if (
        frame[["slide_id", "Patient ID"]].isna().any().any()
        or not frame["slide_id"].is_unique
        or set(frame["y_true"]) != {0, 1}
        or not pd.to_numeric(frame["y_prob"], errors="coerce").between(0, 1).all()
        or not frame["fold"].isin(range(5)).all()
        or not by_patient["y_true"].nunique().eq(1).all()
        or not by_patient["fold"].nunique().eq(1).all()
    ):
        st.warning(
            f"Cannot calculate patient ROC AUC from `results/{filename}`. "
            "Expected one score per slide and one consistent outcome and fold per patient."
        )
        return None
    patients = by_patient.agg(outcome=("y_true", "first"), score=("y_prob", "mean"))
    return roc_auc_score(patients["outcome"], patients["score"])


def render_supervised_comparison():
    st.header("Supervised comparison")
    st.write(
        "UNI2-h + logistic regression vs. ResNet50 + logistic regression. "
        "Both use the same classifier family and tissue mean pooling, so this comparison "
        "primarily tests the frozen feature extractors."
    )
    st.caption(
        "Shared evaluation: five patient-grouped folds from `data/folds_risk2yr.csv`, "
        "covering 346 labeled slides from 287 patients. Each patient's slides stay in one fold."
    )

    summary, fold_frames = [], {}
    for encoder, prefix in SUPERVISED_EXPORTS.items():
        folds = read_fold_metrics(f"{prefix}_folds.csv")
        patient_auc = pooled_patient_auc(f"{prefix}_predictions.csv")
        row = {"Feature extractor": encoder}
        if folds is not None:
            fold_frames[encoder] = folds
            for metric, label in FOLD_METRICS.items():
                row[label] = f"{folds[metric].mean():.3f} ± {folds[metric].std():.3f}"
        if patient_auc is not None:
            row["Pooled patient ROC AUC"] = f"{patient_auc:.4f}"
        summary.append(row)

    if any(len(row) > 1 for row in summary):
        st.subheader("Held-out evaluation summary")
        summary_table = pd.DataFrame(summary).reindex(
            columns=["Feature extractor", *FOLD_METRICS.values(), "Pooled patient ROC AUC"]
        )
        st.dataframe(summary_table.fillna("Unavailable"), hide_index=True)
        st.caption(
            "Slide metrics are mean ± sample standard deviation across the five folds. "
            "For pooled patient ROC AUC, each patient's out-of-fold slide scores are averaged "
            "first; ROC AUC is then calculated once across patients."
        )
        st.write(
            "ROC AUC measures how well scores rank positive cases above negative ones "
            "(0.50 is chance). Balanced accuracy averages sensitivity and specificity; "
            "the saved slide evaluation uses a score threshold of 0.50."
        )

    if fold_frames:
        st.subheader("Slide metrics by held-out fold")
        for column, (metric, label) in zip(st.columns(2), FOLD_METRICS.items()):
            chart_data = pd.DataFrame({
                encoder: frame.set_index("fold")[metric] for encoder, frame in fold_frames.items()
            }).rename_axis("Fold").reset_index()
            column.markdown(f"**{label}**")
            column.line_chart(chart_data, x="Fold", y=list(fold_frames), y_label=label)

        with st.expander("View fold-by-fold results"):
            details = pd.concat(fold_frames, names=["Feature extractor"]).reset_index(level=0)
            st.dataframe(
                details.rename(columns={
                    "fold": "Fold", "best_C": "Selected C", **FOLD_METRICS,
                    "n_test": "Test slides", "n_pos": "Positive test slides",
                }).round({"Slide ROC AUC": 3, "Slide balanced accuracy": 3}),
                hide_index=True,
            )

    st.info(
        "In the saved project evaluation, UNI2-h scored higher, but performance was modest. "
        "Statistical significance, external validity, and probability calibration have not "
        "been established."
    )


def render_exploratory_clustering():
    st.header("Exploratory clustering")
    st.write(
        "K-means grouped patients using image features without using survival labels. "
        "Outcomes were joined afterward. Each rate is deaths before 24 months divided by "
        "patients with known outcomes in that cluster; unknown outcomes still count toward "
        "the cluster total."
    )
    columns = {
        "cluster": "Cluster",
        "n_patients": "Total patients",
        "n_known": "Known outcomes",
        "n_deaths_before_24mo": "Deaths before 24 months",
        "n_unknown": "Unknown outcomes",
        "death_before_24mo_pct": "Observed death before 24 months",
    }

    for encoder, filename in CLUSTER_EXPORTS.items():
        st.subheader(encoder)
        clusters = read_result_csv(filename, (*columns, "encoder", "silhouette"))
        if clusters is None:
            continue
        if not clusters["encoder"].eq(encoder).all():
            st.warning(f"Cannot use `results/{filename}`. Its encoder must be {encoder}.")
            continue
        table = clusters[list(columns)].rename(columns=columns).copy()
        rates = pd.to_numeric(clusters["death_before_24mo_pct"], errors="coerce")
        table[columns["death_before_24mo_pct"]] = rates.map(
            lambda rate: f"{rate:.1f}%" if pd.notna(rate) else "N/A"
        )
        st.dataframe(table, hide_index=True)
        silhouette = pd.to_numeric(clusters["silhouette"], errors="coerce").iloc[0]
        if pd.notna(silhouette):
            st.caption(
                f"Silhouette: {silhouette:.3f}. This describes separation in image-feature "
                "space, not separation of survival outcomes."
            )

    st.info(
        "Cluster IDs are arbitrary and do not match across encoders. The larger observed gap "
        "between ResNet50 clusters does not establish better prediction. ResNet50 clustering "
        "used torchvision ImageNet V2 weights, distinct from the timm encoder used for "
        "supervised app inference."
    )
