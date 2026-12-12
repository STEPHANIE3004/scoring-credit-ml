"""
service.py - Logique de scoring partagée entre l'API et les tests.

Transforme les caractéristiques brutes d'un client en probabilité de défaut,
score sur 1000, niveau de risque et décision, avec les mêmes seuils que
scoring_credit.py.
"""

import pandas as pd

SEUIL_RISQUE_FAIBLE = 0.15
SEUIL_RISQUE_MOYEN = 0.40
SEUIL_DECISION = 0.35


def niveau_risque(prob: float) -> str:
    if prob < SEUIL_RISQUE_FAIBLE:
        return "FAIBLE"
    if prob < SEUIL_RISQUE_MOYEN:
        return "MOYEN"
    return "ELEVE"


def decision(prob: float) -> str:
    return "ACCORDE" if prob < SEUIL_DECISION else "REFUSE OU CONDITIONS RENFORCEES"


def noms_variables(pipe) -> list[str]:
    """Variables d'origine, dans l'ordre vu par le classifieur (après le preprocessing)."""
    return [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]


def importances_variables(pipe) -> list[dict]:
    """Importance de chaque variable dans le modèle, de la plus forte à la plus faible."""
    paires = zip(noms_variables(pipe), pipe.named_steps["clf"].feature_importances_)
    return [{"variable": nom, "importance": round(float(imp), 4)}
            for nom, imp in sorted(paires, key=lambda p: p[1], reverse=True)]


def scorer_client(pipe, client: dict, colonnes: list[str]) -> dict:
    """Score un client. `colonnes` = variables vues à l'entraînement, dans l'ordre."""
    X = pd.DataFrame([{c: client[c] for c in colonnes}])
    for col in X.columns:
        if X[col].dtype == object:
            X[col] = X[col].astype("category")
    prob = float(pipe.predict_proba(X)[0, 1])
    return {
        "prob_defaut": round(prob, 4),
        "score": int(round((1 - prob) * 1000)),
        "risque": niveau_risque(prob),
        "decision": decision(prob),
    }
