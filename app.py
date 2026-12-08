import json
from pathlib import Path

import joblib
import pandas as pd
from flask import Flask, render_template, request

from src.data_loader import (
    DATA_PATH,
    FEATURE_COLUMNS,
    TARGET_MAPPING,
    load_dataset,
)
from src.model_training import METRICS_PATH, PIPELINE_PATH


PROJECT_ROOT = Path(__file__).resolve().parent
app = Flask(__name__)


def load_artifacts():
    missing = [
        str(path)
        for path in (PIPELINE_PATH, METRICS_PATH)
        if not path.is_file()
    ]
    if missing:
        raise RuntimeError(
            "Artefak model belum tersedia. Jalankan "
            "'python train_model.py' terlebih dahulu. Tidak ditemukan: "
            + ", ".join(missing)
        )
    model = joblib.load(PIPELINE_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return model, metrics


model, metrics = load_artifacts()


def get_dataset():
    return load_dataset(DATA_PATH)


def _parse_prediction_form(form, options):
    errors = []
    values = {}
    numeric_ranges = {
        "Age": (18, 100),
        "Credit amount": (1, 1_000_000),
        "Duration": (1, 120),
    }

    for column, (minimum, maximum) in numeric_ranges.items():
        raw_value = form.get(column, "").strip()
        try:
            value = float(raw_value)
            if not value.is_integer():
                raise ValueError
            value = int(value)
            if not minimum <= value <= maximum:
                errors.append(f"{column} harus berada pada rentang {minimum}–{maximum}.")
            values[column] = value
        except ValueError:
            errors.append(f"{column} harus berupa bilangan bulat yang valid.")

    for column in ("Sex", "Job", "Housing", "Saving accounts", "Checking account", "Purpose"):
        value = form.get(column, "").strip()
        allowed_values = options[column]
        if column in ("Saving accounts", "Checking account"):
            allowed_values = allowed_values + ["unknown"]
        if value not in allowed_values:
            errors.append(f"Pilihan {column} tidak dikenal.")
        values[column] = value

    return values, errors


@app.get("/")
def dashboard():
    total = max(sum(metrics["target_distribution"].values()), 1)
    target_percentages = {
        label: count / total * 100
        for label, count in metrics["target_distribution"].items()
    }
    return render_template(
        "index.html",
        metrics=metrics,
        target_percentages=target_percentages,
    )


@app.route("/predict", methods=["GET", "POST"])
def predict():
    options = metrics["feature_options"]
    errors = []
    values = {}
    if request.method == "POST":
        values, errors = _parse_prediction_form(request.form, options)
        if not errors:
            prediction_input = pd.DataFrame(
                [{column: values[column] for column in FEATURE_COLUMNS}],
                columns=FEATURE_COLUMNS,
            )
            predicted_class = int(model.predict(prediction_input)[0])
            probabilities = model.predict_proba(prediction_input)[0]
            bad_probability = float(probabilities[list(model.classes_).index(1)])
            return render_template(
                "result.html",
                values=values,
                risk="bad" if predicted_class == TARGET_MAPPING["bad"] else "good",
                bad_probability=bad_probability,
            )
    return render_template(
        "predict.html",
        options=options,
        errors=errors,
        values=values,
    )


@app.get("/evaluation")
def evaluation():
    return render_template("evaluation.html", metrics=metrics)


@app.get("/dataset")
def dataset():
    dataframe = get_dataset()
    preview = dataframe.head(10)
    preview = preview.astype(object).where(pd.notna(preview), None)
    schema = [
        {
            "name": column,
            "dtype": str(dataframe[column].dtype),
            "missing": int(dataframe[column].isna().sum()),
        }
        for column in dataframe.columns
    ]
    return render_template(
        "dataset.html",
        preview=preview.to_dict(orient="records"),
        columns=preview.columns.tolist(),
        schema=schema,
        row_count=int(len(dataframe)),
        column_count=int(len(dataframe.columns)),
        target_distribution=metrics["target_distribution"],
    )


if __name__ == "__main__":
    app.run()
