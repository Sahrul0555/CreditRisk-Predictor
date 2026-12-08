import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.data_loader import DATA_PATH, FEATURE_COLUMNS, TARGET_COLUMN, TARGET_MAPPING, load_dataset
from src.preprocessing import build_preprocessor


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_DIRECTORY = PROJECT_ROOT / "models"
PIPELINE_PATH = MODEL_DIRECTORY / "credit_risk_pipeline.joblib"
METRICS_PATH = MODEL_DIRECTORY / "metrics.json"
ROC_PATH = PROJECT_ROOT / "static" / "images" / "roc_curve.png"
RANDOM_STATE = 42
TEST_SIZE = 0.2


def train_and_evaluate(data_path=DATA_PATH):
    dataframe = load_dataset(data_path)
    features = dataframe[FEATURE_COLUMNS]
    target = dataframe[TARGET_COLUMN].map(TARGET_MAPPING).astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=target,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
        ]
    )
    pipeline.fit(x_train, y_train)

    predictions = pipeline.predict(x_test)
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["good", "bad"],
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    false_positive_rate, true_positive_rate, thresholds = roc_curve(
        y_test, probabilities
    )
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_bad": float(precision_score(y_test, predictions, pos_label=1, zero_division=0)),
        "recall_bad": float(recall_score(y_test, predictions, pos_label=1, zero_division=0)),
        "f1_bad": float(f1_score(y_test, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, probabilities)),
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "roc_curve": {
            "false_positive_rate": false_positive_rate.tolist(),
            "true_positive_rate": true_positive_rate.tolist(),
            "thresholds": [
                float(value) if np.isfinite(value) else None for value in thresholds
            ],
        },
        "dataset_rows": int(len(dataframe)),
        "feature_count": int(len(FEATURE_COLUMNS)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "random_state": RANDOM_STATE,
        "target_distribution": {
            str(label): int(count)
            for label, count in dataframe[TARGET_COLUMN].value_counts().items()
        },
        "feature_options": {
            column: sorted(dataframe[column].dropna().astype(str).unique().tolist())
            for column in [
                "Sex",
                "Job",
                "Housing",
                "Saving accounts",
                "Checking account",
                "Purpose",
            ]
        },
    }

    MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)
    ROC_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, PIPELINE_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _save_roc_plot(false_positive_rate, true_positive_rate, metrics["roc_auc"])

    return metrics


def _save_roc_plot(false_positive_rate, true_positive_rate, roc_auc):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(7, 5))
    axis.plot(
        false_positive_rate,
        true_positive_rate,
        color="#2563eb",
        linewidth=2,
        label=f"Logistic Regression (AUC = {roc_auc:.3f})",
    )
    axis.plot([0, 1], [0, 1], color="#94a3b8", linestyle="--", label="Baseline")
    axis.set(
        xlim=(0, 1),
        ylim=(0, 1.02),
        xlabel="False Positive Rate",
        ylabel="True Positive Rate",
        title="Kurva ROC - Test Set",
    )
    axis.grid(alpha=0.2)
    axis.legend(loc="lower right")
    figure.tight_layout()
    figure.savefig(ROC_PATH, dpi=140)
    plt.close(figure)


if __name__ == "__main__":
    result = train_and_evaluate()
    print(json.dumps({key: value for key, value in result.items() if key != "roc_curve"}, indent=2))
