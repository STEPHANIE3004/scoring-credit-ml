"""
API de scoring crédit (FastAPI).

Lancer :  uvicorn api.main:app --reload     puis ouvrir http://localhost:8000/docs
Variables d'environnement : MODEL_DIR (dossier contenant model.joblib et metrics.json, défaut « models »)
"""

import json
import os
from functools import lru_cache
from typing import Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from service import scorer_client

app = FastAPI(
    title="API de scoring crédit",
    description="Probabilité de défaut d'un emprunteur (German Credit, Random Forest).",
    version="1.0.0",
)


class Client(BaseModel):
    """Les 20 caractéristiques du jeu German Credit, valeurs contrôlées."""
    checking_status: Literal["<0", "0<=X<200", ">=200", "no checking"]
    duration: int = Field(gt=0, le=120, description="Durée du crédit en mois")
    credit_history: Literal["no credits/all paid", "all paid", "existing paid",
                            "delayed previously", "critical/other existing credit"]
    purpose: Literal["new car", "used car", "furniture/equipment", "radio/tv",
                     "domestic appliance", "repairs", "education", "retraining",
                     "business", "other"]
    credit_amount: float = Field(gt=0, description="Montant demandé")
    savings_status: Literal["<100", "100<=X<500", "500<=X<1000", ">=1000", "no known savings"]
    employment: Literal["unemployed", "<1", "1<=X<4", "4<=X<7", ">=7"]
    installment_commitment: int = Field(ge=1, le=4)
    personal_status: Optional[Literal["male div/sep", "female div/dep/mar",
                                      "male single", "male mar/wid"]] = None
    other_parties: Literal["none", "co applicant", "guarantor"]
    residence_since: int = Field(ge=1, le=4)
    property_magnitude: Literal["real estate", "life insurance", "car", "no known property"]
    age: int = Field(ge=18, le=100)
    other_payment_plans: Literal["bank", "stores", "none"]
    housing: Literal["rent", "own", "for free"]
    existing_credits: int = Field(ge=1, le=10)
    job: Literal["unemp/unskilled non res", "unskilled resident", "skilled",
                 "high qualif/self emp/mgmt"]
    num_dependents: int = Field(ge=0, le=10)
    own_telephone: Literal["none", "yes"]
    foreign_worker: Optional[Literal["yes", "no"]] = None


class Resultat(BaseModel):
    prob_defaut: float
    score: int
    risque: Literal["FAIBLE", "MOYEN", "ELEVE"]
    decision: str


@lru_cache
def charger():
    dossier = os.getenv("MODEL_DIR", "models")
    pipe = joblib.load(os.path.join(dossier, "model.joblib"))
    with open(os.path.join(dossier, "metrics.json"), encoding="utf-8") as f:
        metrics = json.load(f)
    return pipe, metrics


@app.get("/health")
def health():
    try:
        _, m = charger()
    except FileNotFoundError:
        raise HTTPException(503, "Modèle absent : lancer python train.py")
    return {"statut": "ok", "modele": m["modele"], "auc_roc": m["auc_roc"],
            "variables_sensibles_retirees": m["variables_sensibles_retirees"]}


@app.post("/score", response_model=Resultat)
def score(client: Client):
    pipe, m = charger()
    donnees = client.model_dump()
    manquantes = [v for v in m["variables"] if donnees.get(v) is None]
    if manquantes:
        raise HTTPException(422, f"Variables requises par ce modèle : {', '.join(manquantes)}")
    return scorer_client(pipe, donnees, m["variables"])
