# 📊 Scoring Crédit — Pipeline ML Bancaire (Bâle II / Bâle III)

Pipeline complet de machine learning pour le calcul de **Probability of Default (PD)**, sur le **German Credit Dataset (UCI)**. Couvre l'intégralité du cycle : preprocessing → entraînement → rééquilibrage SMOTE → métriques réglementaires → scoring en production.

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline%20%7C%20CV%205--fold-orange)
![XGBoost](https://img.shields.io/badge/XGBoost-SMOTE-red)
![Métrique](https://img.shields.io/badge/Métrique-AUC%20%7C%20Gini%20%7C%20KS-green)

---

## 🎯 Ce que ce projet démontre

Ce pipeline implémente les **mêmes étapes qu'un modèle de scoring bancaire réel** :

| Étape | Implémentation |
|-------|---------------|
| Dataset | **German Credit (UCI via OpenML)** — 1000 clients, 20 variables réelles |
| Preprocessing | `ColumnTransformer` — imputation, OrdinalEncoder, StandardScaler |
| Modélisation | Logistic Regression, Random Forest, Gradient Boosting, **XGBoost** |
| Rééquilibrage | **SMOTE** sur les données d'entraînement (30 % de défauts) |
| Validation | Stratified K-Fold 5 splits — zéro data leakage |
| Métriques Bâle II | **AUC-ROC, Gini, KS-Statistic** — standard industrie |
| Scoring production | Nouvelle instance → PD% + score 0–1000 + décision |
| Persistance | Sauvegarde joblib du meilleur modèle |

---

## 📈 Résultats obtenus

| Modèle | AUC-ROC | Gini | KS-Statistic |
|--------|---------|------|-------------|
| **Random Forest** | **0.805** | **0.610** | **0.49** |
| XGBoost + SMOTE | 0.800 | 0.600 | 0.52 |
| Gradient Boosting | 0.787 | 0.573 | 0.46 |
| Logistic Regression | 0.740 | 0.481 | 0.39 |

Mesures sur un seul découpage (200 clients de test). En validation croisée répétée (5 × 5 découpages), l'AUC moyenne du Random Forest est de **0,79** : c'est l'estimation la plus représentative.

**Lecture des métriques :**  
- **AUC-ROC** : capacité discriminante globale (1 = parfait, 0.5 = aléatoire). Seuil acceptable Bâle II : > 0.70 ✅  
- **Gini = 2×AUC−1** : indicateur standard banques françaises (Gini > 0.50 = bon modèle) ✅  
- **KS-Statistic** : écart max entre distribution bons/mauvais payeurs — mesure le pouvoir de tri au seuil optimal

---

## 🚀 Mise en production : API, tests, Docker, CI

Le modèle est servi par une **API FastAPI** qui valide chaque demande (catégories autorisées, âge minimum, montants positifs) avant de calculer le score.

```bash
pip install -r requirements.txt -r requirements-api.txt
python train.py --sans-variables-sensibles   # entraîne et enregistre models/model.joblib + metrics.json
uvicorn api.main:app --reload
```

- **http://localhost:8000/** : page de démonstration (`demo.html`). Elle appelle l'API à chaque calcul ; les champs, les seuils, les métriques et l'importance des variables viennent du modèle chargé. Ouverte directement depuis le disque, sans l'API, elle ne peut rien calculer.
- **http://localhost:8000/docs** : documentation interactive.

Exemple d'appel :

```bash
curl -X POST http://localhost:8000/score -H "Content-Type: application/json" -d '{
  "checking_status": ">=200", "duration": 12, "credit_history": "all paid",
  "purpose": "furniture/equipment", "credit_amount": 5000, "savings_status": "500<=X<1000",
  "employment": ">=7", "installment_commitment": 2, "other_parties": "none",
  "residence_since": 4, "property_magnitude": "real estate", "age": 38,
  "other_payment_plans": "none", "housing": "own", "existing_credits": 1,
  "job": "skilled", "num_dependents": 1, "own_telephone": "yes"}'
```

Réponse : `{"prob_defaut": ..., "score": ..., "risque": "FAIBLE|MOYEN|ELEVE", "decision": ...}`.
Seuils : risque faible sous 15 %, moyen sous 40 % ; crédit accordé sous 35 % de probabilité de défaut.

**Avec Docker** (le modèle est entraîné pendant la construction de l'image) :

```bash
docker build -t scoring-credit-api .
docker run -p 8000:8000 scoring-credit-api
```

**Tests** : `pip install -r requirements-dev.txt && pytest -q` (16 tests, sur un modèle entraîné à partir de données synthétiques, sans connexion). L'intégration continue GitHub Actions lance les tests puis construit et démarre l'image Docker à chaque push.

### Variables sensibles : les retirer ne coûte presque rien

Le jeu German Credit contient `personal_status` (qui mélange sexe et situation familiale) et `foreign_worker`. Un vrai octroi de crédit en Europe ne peut pas s'appuyer sur ces critères. `train.py --sans-variables-sensibles` les retire, et c'est l'option par défaut de l'image Docker. Un test vérifie qu'avec ce modèle, changer le sexe déclaré ne change pas le score.

| Random Forest, même découpage | AUC-ROC | Gini | KS |
| --- | --- | --- | --- |
| 20 variables | 0,805 | 0,610 | 0,49 |
| Sans les 2 variables sensibles | 0,812 | 0,625 | 0,48 |

Sur ce découpage, le modèle sans variables sensibles est légèrement meilleur, mais cet avantage vient du découpage : en validation croisée répétée (5 × 5), l'AUC moyenne est de 0,788 avec ces variables et de 0,786 sans. La différence est négligeable, elles n'apportaient donc rien d'indispensable.

### Exemple de scoring

Le client de démonstration (compte courant ≥ 200, crédit de 5 000 sur 12 mois, 38 ans, propriétaire) obtient avec le modèle à 20 variables une probabilité de défaut de **43,6 %**, soit un score de 564/1000 : risque élevé, crédit refusé ou sous conditions. Avec le modèle sans variables sensibles, celui de la page de démonstration, il obtient 40,7 % et 593/1000, pour la même décision. Un profil peut sembler sûr à l'œil et rester risqué pour le modèle : c'est exactement ce que l'interprétation des variables (SHAP) permettrait d'expliquer, une piste d'amélioration.

---

## 🔧 Dataset — German Credit (UCI)

20 variables réelles collectées sur 1000 clients allemands (Statlog German Credit Data, 1994) :

| Variable (exemple) | Description | Sens économique |
|--------------------|-------------|----------------|
| `checking_status` | Solde compte courant | Liquidité immédiate |
| `duration` | Durée du crédit (mois) | Exposition temporelle |
| `credit_history` | Historique de remboursement | Comportement passé |
| `credit_amount` | Montant demandé (DM) | LGD proxy |
| `savings_status` | Épargne disponible | Capacité absorption chocs |
| `employment` | Ancienneté emploi | Stabilité des revenus |
| `age` | Âge du client | Profil de risque cycle de vie |
| `housing` | Statut logement | Stabilité patrimoniale |

---

## 🏗️ Architecture du pipeline sklearn

```python
Pipeline([
    ('imputer',  SimpleImputer(strategy='median')),    # Gestion valeurs manquantes
    ('scaler',   StandardScaler()),                    # Normalisation Z-score
    ('model',    LogisticRegression(C=1.0, ...))       # Modèle interchangeable
])
```

Le pipeline garantit l'absence de data leakage : `fit` uniquement sur le train set, `transform` appliqué identiquement sur test et nouvelles instances.

---

## ⚠️ Limites connues

**Pas de calibration de probabilité.** La PD brute du modèle n'est pas calibrée par isotonic regression ou Platt scaling — nécessaire en banque pour que `PD = 5%` signifie réellement "5 clients sur 100 font défaut".

**Pas de validation temporelle (backtesting).** Un vrai modèle Bâle II est validé sur des fenêtres temporelles out-of-time, pas seulement en train/test split. Cette étape nécessite des données historiques datées.

**Interprétabilité limitée.** Random Forest et Gradient Boosting produisent les meilleures métriques mais sont des boîtes noires. En banque, la Logistic Regression est souvent préférée pour satisfaire aux exigences d'explicabilité réglementaire (SREP, EBA guidelines).

**Taille du dataset.** Le German Credit UCI (1000 clients) est un benchmark académique reconnu mais reste petit pour un modèle en production réelle — un portefeuille bancaire comporte typiquement plusieurs dizaines de milliers de clients.

---

## 🗂️ Structure

```
scoring-credit-ml/
├── scoring_credit.py        ← Benchmark des 4 modèles, rapport graphique
├── train.py                 ← Entraîne le modèle servi par l'API (option --sans-variables-sensibles)
├── service.py               ← Calcul du score, du niveau de risque et de la décision
├── api/main.py              ← API FastAPI : / (démo), /health, /modele et /score
├── demo.html                ← Page de démonstration, servie par l'API
├── tests/                   ← 16 tests pytest (API, démo, validation, seuils, variables sensibles)
├── Dockerfile               ← Image de l'API
├── .github/workflows/ci.yml ← Tests + construction Docker à chaque push
├── docs/screenshot_scoring.png
├── requirements.txt, requirements-api.txt, requirements-dev.txt
└── README.md
```

## ⚙️ Installation & Lancement

```bash
pip install -r requirements.txt
python scoring_credit.py
# → Télécharge les données, entraîne 4 modèles, affiche métriques + rapport graphique 6 panneaux
```

## 🛠️ Technologies

**Python 3** · **scikit-learn** (Pipeline, StratifiedKFold) · **pandas** · **numpy** · **matplotlib** · **joblib**

## 👩‍💻 Auteure

**Vanelle Stéphanie MANGOUA** — Recherche d'alternance en IA & Systèmes Embarqués
