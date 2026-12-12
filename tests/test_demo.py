"""La page de démonstration et la route /modele qui l'alimente."""

import pytest
from fastapi.testclient import TestClient

from conftest import CATEGORIES, CLIENT_OK, ORDRE


@pytest.fixture
def client_sans_modele(tmp_path, monkeypatch):
    from api.main import app, charger
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    charger.cache_clear()
    yield TestClient(app)
    charger.cache_clear()


def test_accueil_sert_la_demo(client_api):
    r = client_api.get("/")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert 'id="score-num"' in r.text


def test_modele_decrit_tous_les_champs(client_api):
    champs = client_api.get("/modele").json()["champs"]
    assert list(champs) == ORDRE
    for nom, valeurs in CATEGORIES.items():
        assert champs[nom]["valeurs"] == valeurs
    assert champs["age"] == {"min": 18, "max": 100}
    assert champs["duration"] == {"min": 1, "max": 120}


def test_modele_sans_sensibles_ne_les_demande_pas(client_api_sans_sensibles):
    m = client_api_sans_sensibles.get("/modele").json()
    assert not {"personal_status", "foreign_worker"} & set(m["champs"])
    assert not {"personal_status", "foreign_worker"} & {i["variable"] for i in m["importances"]}


def test_importances_viennent_du_modele(client_api):
    importances = client_api.get("/modele").json()["importances"]
    valeurs = [i["importance"] for i in importances]
    assert {i["variable"] for i in importances} == set(ORDRE)
    assert sum(valeurs) == pytest.approx(1, abs=0.01)
    assert valeurs == sorted(valeurs, reverse=True)
    # les données synthétiques ne font dépendre le défaut que de « duration » et « checking_status »
    assert "duration" in [i["variable"] for i in importances[:3]]


def test_modele_expose_les_seuils(client_api):
    assert client_api.get("/modele").json()["seuils"] == {
        "risque_faible": 0.15, "risque_moyen": 0.40, "decision": 0.35}


def test_score_stable_pour_un_meme_client(client_api):
    scores = {client_api.post("/score", json=CLIENT_OK).text for _ in range(3)}
    assert len(scores) == 1


@pytest.mark.parametrize("appel", [
    lambda c: c.get("/modele"),
    lambda c: c.post("/score", json=CLIENT_OK),
])
def test_modele_absent_repond_503(client_sans_modele, appel):
    assert appel(client_sans_modele).status_code == 503
