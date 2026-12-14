import json
from pathlib import Path
import pandas as pd
import joblib

A = Path("artifacts")

print("=== 1. Fichiers ===")
for f in ["model.keras", "best_model.keras", "preprocessor.joblib",
          "metrics.json", "history.csv"]:
    p = A / f
    if p.exists() and p.stat().st_size > 0:
        print(f"OK        {f}  ({p.stat().st_size} octets)")
    else:
        print(f"MANQUANT  {f}")

print("\n=== 2. metrics.json ===")
print(json.dumps(json.load(open(A / "metrics.json")), indent=2))

print("\n=== 3. history.csv ===")
h = pd.read_csv(A / "history.csv")
print("Nombre d'époques :", len(h))
print("Colonnes :", list(h.columns))
print(h.tail(3))

print("\n=== 4. Préprocesseur ===")
joblib.load(A / "preprocessor.joblib")
print("Chargé sans erreur")

print("\n=== 5. Modèle ===")
import tensorflow as tf
m = tf.keras.models.load_model(A / "best_model.keras")
print("Chargé sans erreur, forme d'entrée :", m.input_shape)
