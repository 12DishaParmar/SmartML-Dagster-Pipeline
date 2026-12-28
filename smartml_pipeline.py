
import os
import pandas as pd

from dagster import (
    asset,
    Definitions,
    fs_io_manager
)

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

import matplotlib.pyplot as plt
import seaborn as sns

PROJECT_DIR = "/content/drive/MyDrive/SmartML"

DATA_PATH = os.path.join(
    PROJECT_DIR, "data",
    "WA_Fn-UseC_-Telco-Customer-Churn.csv"
)

@asset
def raw_data():
    return pd.read_csv(DATA_PATH)


@asset
def cleaned_data(raw_data):
    data = raw_data.copy()
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )
    data.drop(columns=["customerID"], inplace=True)
    return data


@asset
def train_test_data(cleaned_data):
    X = cleaned_data.drop(columns=["Churn"])
    y = cleaned_data["Churn"].map({"No": 0, "Yes": 1})

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20,
        random_state=42, stratify=y
    )

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }


def train_model(data, model):
    X_train = data["X_train"]
    y_train = data["y_train"]

    numeric_features = X_train.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_features = X_train.select_dtypes(
        include=["object"]
    ).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric_features),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_features)
    ])

    pipeline = Pipeline([
        ("preprocessing", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)
    return pipeline


@asset
def decision_tree_model(train_test_data):
    return train_model(
        train_test_data,
        DecisionTreeClassifier(
            max_depth=6,
            random_state=42,
            class_weight="balanced"
        )
    )


@asset
def random_forest_model(train_test_data):
    return train_model(
        train_test_data,
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            class_weight="balanced",
            n_jobs=-1
        )
    )


@asset
def logistic_regression_model(train_test_data):
    return train_model(
        train_test_data,
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )


@asset
def svm_model(train_test_data):
    return train_model(
        train_test_data,
        SVC(kernel="rbf", class_weight="balanced")
    )


@asset
def model_evaluation(
    train_test_data,
    decision_tree_model,
    random_forest_model,
    logistic_regression_model,
    svm_model
):
    X_test = train_test_data["X_test"]
    y_test = train_test_data["y_test"]

    models = {
        "Decision Tree": decision_tree_model,
        "Random Forest": random_forest_model,
        "Logistic Regression": logistic_regression_model,
        "SVM": svm_model
    }

    rows = []

    for name, model in models.items():
        predictions = model.predict(X_test)

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            )
        })

    return pd.DataFrame(rows)


@asset
def model_comparison(model_evaluation):
    os.makedirs(
        os.path.join(PROJECT_DIR, "outputs", "plots"),
        exist_ok=True
    )

    model_evaluation.to_csv(
        os.path.join(PROJECT_DIR, "outputs", "model_metrics.csv"),
        index=False
    )

    for metric in ["Accuracy", "F1 Score"]:
        plt.figure(figsize=(10, 5))
        sns.barplot(
            data=model_evaluation,
            x="Model",
            y=metric
        )
        plt.title(f"Model {metric} Comparison")
        plt.ylim(0, 1)
        plt.xticks(rotation=15)
        plt.tight_layout()

        filename = metric.lower().replace(" ", "_") + "_comparison.png"

        plt.savefig(
            os.path.join(
                PROJECT_DIR, "outputs", "plots", filename
            )
        )
        plt.close()

    return model_evaluation


defs = Definitions(
    assets=[
        raw_data,
        cleaned_data,
        train_test_data,
        decision_tree_model,
        random_forest_model,
        logistic_regression_model,
        svm_model,
        model_evaluation,
        model_comparison
    ],
    resources={
        "io_manager": fs_io_manager.configured({
            "base_dir": os.path.join(
                PROJECT_DIR, "dagster_storage"
            )
        })
    }
)
