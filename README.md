# Detección de fraudes bancarios con Machine Learning en AWS EC2

## Objetivo

Desarrollar un modelo de clasificación capaz de detectar transacciones bancarias fraudulentas mediante Random Forest, validación cruzada y optimización automática de hiperparámetros en una instancia Ubuntu de AWS EC2.

## Tecnologías utilizadas

- AWS EC2
- Ubuntu Server
- Python
- Pandas y NumPy
- Scikit-learn
- Joblib
- Boto3
- Git y GitHub

## Metodología

Se generó un conjunto de datos simulado de 1,000 transacciones bancarias con ocho características. Los datos se dividieron en 80% para entrenamiento y 20% para pruebas.

Se utilizó StandardScaler para estandarizar las características y GridSearchCV para evaluar 12 combinaciones de hiperparámetros mediante validación cruzada de cinco particiones.

## Instalación y ejecución

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 practica_fraude_ec2.py
```

## Resultados de referencia

| Métrica | Resultado |
|---|---:|
| Accuracy | 95.5% |
| Recall de fraude | 66.67% |
| ROC-AUC | 0.8406 |
| Fraudes detectados | 14 |
| Fraudes no detectados | 7 |

## Conclusión personal

Considero que el modelo Random Forest presenta un buen desempeño general para distinguir transacciones normales de fraudulentas, ya que obtuvo un ROC-AUC de 0.8406.

Sin embargo, el Recall de la clase Fraude fue de aproximadamente 66.67%, lo que significa que el modelo logró detectar 14 de las 21 transacciones fraudulentas del conjunto de prueba.

Aunque los resultados son favorables, considero necesario mejorar el Recall, debido a que las transacciones fraudulentas no detectadas pueden generar pérdidas económicas para una institución bancaria.

La serialización del modelo y del escalador mediante Joblib permite reutilizar ambos componentes sin ejecutar nuevamente el entrenamiento. Estos archivos pueden almacenarse en AWS S3 y posteriormente integrarse en una API para clasificar nuevas transacciones.

Esta práctica me permitió comprender la importancia de optimizar los hiperparámetros, evaluar modelos con datos desbalanceados y preparar los artefactos necesarios para un futuro despliegue en la nube.
