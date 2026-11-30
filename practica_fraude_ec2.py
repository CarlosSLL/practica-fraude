
import pandas as pd
import numpy as np
import joblib
import boto3
import io

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    recall_score
)

# 1. Generación del dataset
# Simulamos 1000 transacciones bancarias con 8 características.
# Aproximadamente el 90% son normales y el 10% fraudulentas.

X_bank, y_bank = make_classification(
    n_samples=1000,
    n_features=8,
    weights=[0.90, 0.10],
    random_state=42
)

print("Total de transacciones:", len(y_bank))
print("Transacciones normales:", np.sum(y_bank == 0))
print("Transacciones fraudulentas:", np.sum(y_bank == 1))

# 2. División del conjunto de datos
# 80% para entrenamiento y 20% para pruebas.
# Stratify conserva la proporción de ambas clases.

X_train, X_test, y_train, y_test = train_test_split(
    X_bank,
    y_bank,
    test_size=0.20,
    random_state=42,
    stratify=y_bank
)

# 3. Estandarización de los datos

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 4. Hiperparámetros que se evaluarán automáticamente

param_grid = {
    'n_estimators': [50, 100],
    'max_depth': [3, 5, 8],
    'criterion': ['gini', 'entropy']
}

# Balanced ayuda a compensar el desbalance de clases.

rf_base = RandomForestClassifier(
    random_state=42,
    class_weight='balanced'
)

# 5. Validación cruzada de cinco particiones
# Se evalúan 12 combinaciones de hiperparámetros.
# Cada combinación se entrena 5 veces.

grid_search = GridSearchCV(
    estimator=rf_base,
    param_grid=param_grid,
    cv=5,
    scoring='roc_auc',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train_scaled, y_train)

# Obtener el modelo con el mejor desempeño.

best_rf = grid_search.best_estimator_

# 6. Evaluación con datos de prueba

y_pred_final = best_rf.predict(X_test_scaled)
y_proba_final = best_rf.predict_proba(X_test_scaled)[:, 1]

recall_fraude = recall_score(y_test, y_pred_final)
roc_auc = roc_auc_score(y_test, y_proba_final)

print("\n=== PIPELINE DE CLASIFICACION EN UBUNTU EC2 ===")

print("\nMejores hiperparametros:")
print(grid_search.best_params_)

print(f"\nROC-AUC validacion cruzada: {grid_search.best_score_:.4f}")

print("\nMatriz de confusion:")
print(confusion_matrix(y_test, y_pred_final))

print("\nReporte de clasificacion:")
print(classification_report(
    y_test,
    y_pred_final,
    target_names=['Normal (0)', 'Fraude (1)']
))

print(f"Recall Fraude: {recall_fraude:.4f}")
print(f"ROC-AUC Score: {roc_auc:.4f}")

# 7. Serialización de artefactos
# Guardamos el modelo y el escalador para reutilizarlos
# sin necesidad de volver a entrenar.

joblib.dump(best_rf, 'modelo_fraude_opt.pkl')
joblib.dump(scaler, 'scaler_fraude.pkl')

print("\nModelo y escalador guardados correctamente.")

# 8. Guardar los resultados de GridSearchCV

resultados = pd.DataFrame(grid_search.cv_results_)
resultados.to_csv('resultados_gridsearch.csv', index=False)

print("Resultados de GridSearchCV guardados en CSV.")

