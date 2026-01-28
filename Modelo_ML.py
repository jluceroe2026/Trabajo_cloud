import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report


DATA_PATH = "tested.csv"
MODEL_PATH = "model.pkl"
RANDOM_STATE = 42


def main():
    # 1) Cargar dataset
    df = pd.read_csv(DATA_PATH)

    # 2) Definir target y features (dejar fuera columnas que no aportan o son ruidosas)
    target = "Survived"
    feature_cols = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]

    if target not in df.columns:
        raise ValueError(f"No encuentro la columna target '{target}' en el dataset.")
    for c in feature_cols:
        if c not in df.columns:
            raise ValueError(f"No encuentro la columna feature '{c}' en el dataset.")

    X = df[feature_cols].copy()
    y = df[target].astype(int)

    # 3) Preprocesamiento: imputación + one-hot
    num_cols = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
    cat_cols = ["Sex", "Embarked"]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocess = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )

    # 4) Train / test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 5) Modelo (breve justificación en README / reporte):
    # Logistic Regression = baseline sólido para clasificación binaria,
    # rápido, interpretable y funciona bien con one-hot.
    clf = Pipeline(steps=[
        ("preprocess", preprocess),
        ("model", LogisticRegression(max_iter=2000))
    ])

    clf.fit(X_train, y_train)

    # 6) Evaluación explícita
    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)

    print("=== Evaluación en TEST ===")
    print(f"Accuracy : {acc:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, digits=4))

    # 7) Exportar modelo a .pkl
    joblib.dump(clf, MODEL_PATH)
    print(f"\n✅ Modelo exportado en: {MODEL_PATH}")


if __name__ == "__main__":
    main()
