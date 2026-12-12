"""
train.py - Entraîne le modèle servi par l'API et enregistre ses métriques.

Usage :
    python train.py                         # les 20 variables du jeu de données
    python train.py --sans-variables-sensibles
        # retire personal_status (sexe et situation familiale) et foreign_worker,
        # qu'un vrai octroi de crédit en Europe ne peut pas utiliser (non-discrimination)

Produit : models/model.joblib et models/metrics.json
"""

import argparse
import json
import os
from datetime import datetime, timezone

import joblib
import numpy as np
import sklearn
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from scoring_credit import (RANDOM_STATE, TEST_SIZE, charger_dataset,
                            construire_modeles, construire_preprocessor)

VARIABLES_SENSIBLES = ["personal_status", "foreign_worker"]
MODEL_NAME = "Random Forest"  # meilleur modèle du benchmark (AUC 0,804)


def ks_stat(y_true, prob):
    fpr, tpr, _ = roc_curve(y_true, prob)
    return float(np.max(tpr - fpr))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sans-variables-sensibles", action="store_true")
    ap.add_argument("--sortie", default="models")
    a = ap.parse_args()

    X, y = charger_dataset()
    if a.sans_variables_sensibles:
        X = X.drop(columns=VARIABLES_SENSIBLES)

    preprocessor, _, _ = construire_preprocessor(X)
    pipe = construire_modeles(preprocessor)[MODEL_NAME]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y)
    pipe.fit(X_train, y_train)

    prob = pipe.predict_proba(X_test)[:, 1]
    auc = float(roc_auc_score(y_test, prob))
    metrics = {
        "modele": MODEL_NAME,
        "auc_roc": round(auc, 4),
        "gini": round(2 * auc - 1, 4),
        "ks": round(ks_stat(y_test, prob), 4),
        "variables": list(X.columns),
        "variables_sensibles_retirees": a.sans_variables_sensibles,
        "categories": {c: [str(v) for v in X[c].cat.categories]
                       for c in X.select_dtypes("category").columns},
        "scikit_learn": sklearn.__version__,
        "entraine_le": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    os.makedirs(a.sortie, exist_ok=True)
    joblib.dump(pipe, os.path.join(a.sortie, "model.joblib"))
    with open(os.path.join(a.sortie, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"[OK] {MODEL_NAME} : AUC {metrics['auc_roc']}  Gini {metrics['gini']}  KS {metrics['ks']}")


if __name__ == "__main__":
    main()
