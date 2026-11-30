import joblib
from sklearn.datasets import make_classification

# Cargar los archivos previamente entrenados
modelo = joblib.load('modelo_fraude_opt.pkl')
scaler = joblib.load('scaler_fraude.pkl')

# Obtener una transaccion simulada
X, y = make_classification(
    n_samples=1000,
    n_features=8,
    weights=[0.90, 0.10],
    random_state=42
)

transaccion = X[0:1]

# Aplicar la misma transformacion del entrenamiento
transaccion_scaled = scaler.transform(transaccion)

# Realizar la prediccion
prediccion = modelo.predict(transaccion_scaled)[0]
probabilidad = modelo.predict_proba(transaccion_scaled)[0][1]

print("Prediccion:", "Fraude" if prediccion == 1 else "Normal")
print(f"Probabilidad estimada de fraude: {probabilidad:.2%}")

