"""
API de scoring crédit (FastAPI).

Lancer :  uvicorn api.main:app --reload
    http://localhost:8000/      page de démonstration
    http://localhost:8000/docs  documentation interactive
Variables d'environnement : MODEL_DIR (dossier contenant model.joblib et metrics.json, défaut « models »)
"""

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional

import joblib
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from service import (SEUIL_DECISION, SEUIL_RISQUE_FAIBLE, SEUIL_RISQUE_MOYEN,
                     importances_variables, scorer_client)

DEMO = Path(__file__).resolve().parent.parent / "demo.html"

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


def modele_charge():
    try:
        return charger()
    except FileNotFoundError:
        raise HTTPException(503, "Modèle absent : lancer python train.py")


def champs_attendus(variables: list[str]) -> dict:
    """Valeurs permises pour chaque variable, lues dans les règles de validation de Client."""
    proprietes = Client.model_json_schema()["properties"]
    champs = {}
    for nom in variables:
        regle = proprietes[nom]
        regle = regle.get("anyOf", [regle])[0]  # champ optionnel : la règle précède « null »
        if "enum" in regle:
            champs[nom] = {"valeurs": regle["enum"]}
        else:
            champs[nom] = {"min": regle.get("minimum", 1), "max": regle.get("maximum")}
    return champs


@app.get("/", include_in_schema=False)
def demo():
    return FileResponse(DEMO, media_type="text/html")


@app.get("/health")
def health():
    _, m = modele_charge()
    return {"statut": "ok", "modele": m["modele"], "auc_roc": m["auc_roc"],
            "variables_sensibles_retirees": m["variables_sensibles_retirees"]}


@app.get("/modele")
def modele():
    """Tout ce dont la page de démonstration a besoin : métriques, champs, importances, seuils."""
    pipe, m = modele_charge()
    return {
        "modele": m["modele"],
        "metriques": {k: m.get(k) for k in ("auc_roc", "gini", "ks")},
        "variables_sensibles_retirees": m["variables_sensibles_retirees"],
        "champs": champs_attendus(m["variables"]),
        "importances": importances_variables(pipe),
        "seuils": {"risque_faible": SEUIL_RISQUE_FAIBLE, "risque_moyen": SEUIL_RISQUE_MOYEN,
                   "decision": SEUIL_DECISION},
    }


@app.post("/score", response_model=Resultat)
def score(client: Client):
    pipe, m = modele_charge()
    donnees = client.model_dump()
    manquantes = [v for v in m["variables"] if donnees.get(v) is None]
    if manquantes:
        raise HTTPException(422, f"Variables requises par ce modèle : {', '.join(manquantes)}")
    return scorer_client(pipe, donnees, m["variables"])
