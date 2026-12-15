import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)  # sklearn 1.10 'C' deprecation notice

MANIFEST_PATH = "/home/mnhawara/CS4190FinalProject/data/dataset_manifest.csv"
FEATURE_DIR   = "/home/mnhawara/CS4190FinalProject/features/uni2"
FOLDS_PATH    = "/home/mnhawara/CS4190FinalProject/data/folds_risk2yr.csv"
RESULTS_DIR   = "/home/mnhawara/CS4190FinalProject/results"
os.makedirs(RESULTS_DIR, exist_ok=True)
SEED = 42

manifest = pd.read_csv(MANIFEST_PATH)
labeled = manifest.dropna(subset=["risk_2yr"]).reset_index(drop=True)
labeled["risk_2yr"] = labeled["risk_2yr"].astype(int)

if os.path.exists(FOLDS_PATH):
    # Reuse existing folds so every model sees the same splits
    folds = pd.read_csv(FOLDS_PATH)
    labeled = labeled.drop(columns=["fold"]).merge(folds[["slide_id", "fold"]], on="slide_id")
    print("Loaded existing folds from", FOLDS_PATH)
else:
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    labeled["fold"] = -1
    for f, (_, val_idx) in enumerate(sgkf.split(labeled, y=labeled["risk_2yr"], groups=labeled["Patient ID"])):
        labeled.loc[val_idx, "fold"] = f
    labeled[["slide_id", "Patient ID", "risk_2yr", "fold"]].to_csv(FOLDS_PATH, index=False)
    print("Saved new folds to", FOLDS_PATH)

# Sanity checks: no patient in two folds, and class balance per fold
assert labeled.groupby("Patient ID")["fold"].nunique().max() == 1
print(f"Labeled slides: {len(labeled)}  |  patients: {labeled['Patient ID'].nunique()}")
print(pd.crosstab(labeled["fold"], labeled["risk_2yr"], margins=True))

X_list, dropped = [], []
for slide_id in tqdm(labeled["slide_id"], desc="Loading features"):
    d = torch.load(os.path.join(FEATURE_DIR, f"{slide_id}.pt"))
    emb, tissue = d["embeddings"], d["is_tissue"].bool()
    if tissue.sum() == 0:          # no tissue detected: fall back to all tiles
        dropped.append(slide_id)
        tissue = torch.ones_like(tissue)
    X_list.append(emb[tissue].mean(dim=0).numpy())

X = np.stack(X_list)                       # [n_slides, 1536]
y = labeled["risk_2yr"].to_numpy()
groups = labeled["Patient ID"].to_numpy()
print("X shape:", X.shape, "| slides with no tissue tiles:", len(dropped))

rows, preds = [], []
for f in range(5):
    tr, te = labeled["fold"] != f, labeled["fold"] == f

    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=5000),
    )
    # Pick regularization strength with inner CV, still grouped by patient
    search = GridSearchCV(
        pipe,
        {"logisticregression__C": [1e-4, 1e-3, 1e-2, 1e-1, 1]},
        cv=StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED),
        scoring="roc_auc",
    )
    search.fit(X[tr], y[tr], groups=groups[tr])

    p = search.predict_proba(X[te])[:, 1]
    rows.append({
        "fold": f,
        "best_C": search.best_params_["logisticregression__C"],
        "auc": roc_auc_score(y[te], p),
        "balanced_acc": balanced_accuracy_score(y[te], (p >= 0.5).astype(int)),
        "n_test": int(te.sum()),
        "n_pos": int(y[te].sum()),
    })
    preds.append(pd.DataFrame({"slide_id": labeled.loc[te, "slide_id"],
                               "Patient ID": groups[te], "y_true": y[te], "y_prob": p, "fold": f}))

results = pd.DataFrame(rows)
print(results.round({"auc": 3, "balanced_acc": 3}).to_string(index=False))
print(f"\nAUC:          {results['auc'].mean():.3f} ± {results['auc'].std():.3f}")
print(f"Balanced acc: {results['balanced_acc'].mean():.3f} ± {results['balanced_acc'].std():.3f}")

pred_df = pd.concat(preds, ignore_index=True)
patient = pred_df.groupby("Patient ID").agg(y_true=("y_true", "first"), y_prob=("y_prob", "mean"))
print(f"Patient-level AUC (pooled over folds): {roc_auc_score(patient['y_true'], patient['y_prob']):.3f}")

results.to_csv(os.path.join(RESULTS_DIR, "model1_baseline_folds.csv"), index=False)
pred_df.to_csv(os.path.join(RESULTS_DIR, "model1_baseline_predictions.csv"), index=False)
print("Saved to", RESULTS_DIR)

final_search = GridSearchCV(
    make_pipeline(
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=5000),
    ),
    {"logisticregression__C": [1e-4, 1e-3, 1e-2, 1e-1, 1]},
    cv=StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=SEED),
    scoring="roc_auc",
)
final_search.fit(X, y, groups=groups)

# ThuyAn: Save the fitted classifier so Streamlit can load it without retraining.
model_path = Path(__file__).resolve().parent / "models" / "risk2yr_pipeline.joblib"
model_path.parent.mkdir(parents=True, exist_ok=True)
joblib.dump(final_search.best_estimator_, model_path)
print(f"Saved final classifier (C={final_search.best_params_['logisticregression__C']}) to {model_path}")