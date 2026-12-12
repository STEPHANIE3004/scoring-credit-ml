"""Fixtures : un petit modèle entraîné sur des données synthétiques, sans réseau."""

import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scoring_credit import construire_modeles, construire_preprocessor  # noqa: E402

CATEGORIES = {
    "checking_status": ["<0", "0<=X<200", ">=200", "no checking"],
    "credit_history": ["no credits/all paid", "all paid", "existing paid",
                       "delayed previously", "critical/other existing credit"],
    "purpose": ["new car", "used car", "furniture/equipment", "radio/tv",
                "domestic appliance", "repairs", "education", "retraining", "business", "other"],
    "savings_status": ["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"],
    "employment": ["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"],
    "personal_status": ["male div/sep", "female div/dep/mar", "male single", "male mar/wid"],
    "other_parties": ["none", "co applicant", "guarantor"],
    "property_magnitude": ["real estate", "life insurance", "car", "no known property"],
    "other_payment_plans": ["bank", "stores", "none"],
    "housing": ["rent", "own", "for free"],
    "job": ["unemp/unskilled non res", "unskilled resident", "skilled", "high qualif/self emp/mgmt"],
    "own_telephone": ["none", "yes"],
    "foreign_worker": ["yes", "no"],
}
NUMERIQUES = {"duration": (4, 72), "credit_amount": (250, 18000), "installment_commitment": (1, 4),
              "residence_since": (1, 4), "age": (19, 75), "existing_credits": (1, 4),
              "num_dependents": (1, 2)}
ORDRE = ["checking_status", "duration", "credit_history", "purpose", "credit_amount",
         "savings_status", "employment", "installment_commitment", "personal_status",
         "other_parties", "residence_since", "property_magnitude", "age",
         "other_payment_plans", "housing", "existing_credits", "job", "num_dependents",
         "own_telephone", "foreign_worker"]

CLIENT_OK = {
    "checking_status": ">=200", "duration": 12, "credit_history": "all paid",
    "purpose": "furniture/equipment", "credit_amount": 5000,
    "savings_status": "500<=X<1000", "employment": ">=7", "installment_commitment": 2,
    "personal_status": "male single", "other_parties": "none", "residence_since": 4,
    "property_magnitude": "real estate", "age": 38, "other_payment_plans": "none",
    "housing": "own", "existing_credits": 1, "job": "skilled", "num_dependents": 1,
    "own_telephone": "yes", "foreign_worker": "yes",
}


def donnees_synthetiques(n=300, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({c: (pd.Categorical(rng.choice(CATEGORIES[c], n), categories=CATEGORIES[c])
                           if c in CATEGORIES else rng.integers(*NUMERIQUES[c], n))
                       for c in ORDRE})
    # défaut plus fréquent pour les longues durées sans compte courant : un signal à apprendre
    risque = (df["duration"] > 36).astype(int) + (df["checking_status"] == "<0").astype(int)
    y = pd.Series((rng.random(n) < 0.15 + 0.3 * risque).astype(int))
    return df, y


def entrainer(dossier, sans_sensibles=False):
    X, y = donnees_synthetiques()
    if sans_sensibles:
        X = X.drop(columns=["personal_status", "foreign_worker"])
    pre, _, _ = construire_preprocessor(X)
    pipe = construire_modeles(pre)["Random Forest"].fit(X, y)
    joblib.dump(pipe, os.path.join(dossier, "model.joblib"))
    with open(os.path.join(dossier, "metrics.json"), "w") as f:
        json.dump({"modele": "Random Forest", "auc_roc": 0.0, "variables": list(X.columns),
                   "variables_sensibles_retirees": sans_sensibles}, f)


@pytest.fixture
def client_api(tmp_path, monkeypatch):
    entrainer(tmp_path)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    from fastapi.testclient import TestClient
    from api.main import app, charger
    charger.cache_clear()
    yield TestClient(app)
    charger.cache_clear()


@pytest.fixture
def client_api_sans_sensibles(tmp_path, monkeypatch):
    entrainer(tmp_path, sans_sensibles=True)
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    from fastapi.testclient import TestClient
    from api.main import app, charger
    charger.cache_clear()
    yield TestClient(app)
    charger.cache_clear()
