# PrêtClair — prototype ANN
Interface et notebook pédagogiques en français; aucune décision de crédit.

## Installation / exécution (Python 3.11 recommandé)
```bash
python3.11 -m venv .venv
source .venv/bin/activate  # Windows : .venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```
CSV `Loan+Approval+Prediction.csv` attendu près de train.py (ou dans data/); erreur explicite si absent. Exécuter le notebook `Loan_Approval_ANN.ipynb` dans le même dossier.

## Déploiement Streamlit Community Cloud
Pousser le projet sur GitHub, exécuter `python train.py`, puis committer `artifacts/` (model.keras, best_model.keras, preprocessor.joblib, metrics.json, history.csv, cv_results.csv, cv_history.csv, learning_curves.png) : l’application exige ces artefacts pour inférence. Sur Community Cloud, sélectionner dépôt/branche et `app.py` comme Main file path, puis déployer. Python 3.11 recommandé, précisé dans runtime.txt.

Imputations ajustées sur train uniquement, également dans chaque pli de CV. Jeu historique modeste et potentiellement biaisé; exclut Loan_ID, Gender, Self_Employed. Validation externe et équité nécessaires avant tout usage sensible.
