from conftest import CLIENT_OK

from service import decision, niveau_risque


def test_health(client_api):
    r = client_api.get("/health")
    assert r.status_code == 200
    assert r.json()["statut"] == "ok"


def test_score_client_valide(client_api):
    r = client_api.post("/score", json=CLIENT_OK)
    assert r.status_code == 200
    res = r.json()
    assert 0 <= res["prob_defaut"] <= 1
    assert 0 <= res["score"] <= 1000
    assert res["score"] == round((1 - res["prob_defaut"]) * 1000)
    assert res["risque"] in {"FAIBLE", "MOYEN", "ELEVE"}


def test_categorie_inconnue_refusee(client_api):
    r = client_api.post("/score", json={**CLIENT_OK, "housing": "chateau"})
    assert r.status_code == 422


def test_age_mineur_refuse(client_api):
    r = client_api.post("/score", json={**CLIENT_OK, "age": 16})
    assert r.status_code == 422


def test_variable_manquante_refusee(client_api):
    sans_duree = {k: v for k, v in CLIENT_OK.items() if k != "duration"}
    assert client_api.post("/score", json=sans_duree).status_code == 422


def test_modele_avec_sensibles_exige_ces_variables(client_api):
    sans = {k: v for k, v in CLIENT_OK.items() if k not in ("personal_status", "foreign_worker")}
    assert client_api.post("/score", json=sans).status_code == 422


def test_modele_sans_sensibles_les_ignore(client_api_sans_sensibles):
    sans = {k: v for k, v in CLIENT_OK.items() if k not in ("personal_status", "foreign_worker")}
    r1 = client_api_sans_sensibles.post("/score", json=sans)
    r2 = client_api_sans_sensibles.post("/score", json={**CLIENT_OK, "personal_status": "female div/dep/mar"})
    assert r1.status_code == r2.status_code == 200
    assert r1.json() == r2.json()  # changer le sexe ne change rien au score


def test_seuils():
    assert niveau_risque(0.10) == "FAIBLE"
    assert niveau_risque(0.20) == "MOYEN"
    assert niveau_risque(0.50) == "ELEVE"
    assert decision(0.34) == "ACCORDE"
    assert decision(0.35) != "ACCORDE"
