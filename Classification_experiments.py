import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve
)

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def run_experiment(csv_path, target_col, dataset_name):
    print("\n")
    print(f"ZBIÓR DANYCH: {dataset_name}")

    df = pd.read_csv(csv_path)

    if "id" in df.columns:
        df = df.drop(columns=["id"])

    df = df.dropna()

    print("\nRozkład klas:")
    print(df[target_col].value_counts())

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X = pd.get_dummies(X, drop_first=True)

    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42)
    }

    plt.figure(figsize=(6, 5))

    for name, model in models.items():
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        print(f"\n{name}")
        print(f"Accuracy : {acc:.4f}")
        print(f"Precision: {prec:.4f}")
        print(f"Recall   : {rec:.4f}")
        print(f"F1-score : {f1:.4f}")
        print(f"AUC-ROC  : {auc:.4f}")

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        plt.plot(fpr, tpr, label=f"{name} (AUC={auc:.2f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Krzywa ROC – {dataset_name}")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
run_experiment(
    csv_path="pima-indians-diabetes.csv",
    target_col="class",
    dataset_name="Pima Indians Diabetes"
)

run_experiment(
    csv_path="heart.csv",
    target_col="HeartDisease",
    dataset_name="Heart Disease"
)

run_experiment(
    csv_path="stroke-data.csv",
    target_col="stroke",
    dataset_name="Stroke Dataset"
)

