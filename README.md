# Titanic Survival Prediction API

API REST para predecir la supervivencia de pasajeros del Titanic utilizando un modelo de Machine Learning.

## Descripción del modelo

Se entrenó un modelo de **clasificación binaria** para predecir si un pasajero sobrevive o no al hundimiento del Titanic.

- **Modelo**: Regresión Logística  
- **Librería**: scikit-learn  
- **Target**: `Survived` (0 = No sobrevive, 1 = Sobrevive)  
- **Evaluación**:
  - Separación train / test (80% / 20%)
  - Métricas: Accuracy y ROC AUC  

El modelo fue exportado como archivo `.pkl` y es cargado por la API al iniciar (no se reentrena).


**Ejemplo de request**
{
  "Pclass": 3,
  "Sex": "male",
  "Age": 22,
  "SibSp": 1,
  "Parch": 0,
  "Fare": 7.25,
  "Embarked": "S"
}

**Ejemplo de response**
{
  "survived": 0,
  "probability_survived": 0.12
}
