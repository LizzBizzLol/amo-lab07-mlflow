"""Train and register either Titanic regression model with the same split."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

MODEL = "titanic-fare"
EXPERIMENT = "lab07-titanic-fare"
FEATURES = ["Pclass", "Sex", "Age", "SibSp", "Parch"]


def fit(algorithm: str, csv: Path):
    data = pd.read_csv(csv).dropna(subset=["Fare"])
    x_train, x_test, y_train, y_test = train_test_split(
        data[FEATURES], data["Fare"], test_size=0.2, random_state=42
    )
    preprocess = ColumnTransformer([
        ("age", SimpleImputer(strategy="median"), ["Age"]),
        ("sex", OneHotEncoder(categories=[["female", "male"]], drop="first", sparse_output=False), ["Sex"]),
        ("counts", "passthrough", ["Pclass", "SibSp", "Parch"]),
    ])
    estimator = LinearRegression() if algorithm == "linear" else Ridge(alpha=15.0)
    model = Pipeline([("features", preprocess), ("estimator", estimator)]).fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "mae": float(mean_absolute_error(y_test, predictions)),
        "rmse": float(mean_squared_error(y_test, predictions) ** 0.5),
        "r2": float(r2_score(y_test, predictions)),
    }
    return model, estimator, x_train, x_test, metrics


def train(algorithm: str, csv: Path) -> dict:
    # This model needs no credentials. Avoid recording unrelated environment-variable names.
    os.environ["MLFLOW_RECORD_ENV_VARS_IN_MODEL_LOGGING"] = "false"
    import mlflow
    import mlflow.sklearn
    from mlflow.models import infer_signature
    from mlflow.tracking import MlflowClient

    model, estimator, x_train, x_test, metrics = fit(algorithm, csv)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=type(estimator).__name__) as run:
        params = {
            "algorithm": type(estimator).__name__, "seed": 42, "test_size": 0.2,
            "train_rows": len(x_train), "test_rows": len(x_test),
            "age_median": float(x_train["Age"].median()),
            "dataset_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
            "features": ",".join(FEATURES),
        }
        if algorithm == "ridge":
            params["alpha"] = estimator.alpha
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)
        sample = x_train.head(8).copy()
        sample.loc[sample.index[0], "Age"] = float("nan")
        info = mlflow.sklearn.log_model(
            sk_model=model, name="fare-model", registered_model_name=MODEL,
            serialization_format="skops",
            # Audited types from our pinned NumPy and scikit-learn pipeline.
            skops_trusted_types=["numpy.dtype", "sklearn.compose._column_transformer._RemainderColsList"],
            signature=infer_signature(sample, model.predict(sample)),
            input_example=sample,
            pip_requirements=["mlflow==3.14.0", "scikit-learn==1.6.1", "numpy==2.2.6",
                              "scipy==1.15.3", "pandas==2.2.3", "skops"],
        )
        client = MlflowClient()
        # Verify the registered version and its provenance rather than assuming its number.
        if info.registered_model_version is None:
            raise RuntimeError("MLflow did not return the registered version")
        version = client.get_model_version(MODEL, str(info.registered_model_version))
        if client.get_logged_model(info.model_id).source_run_id != run.info.run_id:
            raise RuntimeError("Registry version provenance does not match the current run")
        client.set_model_version_tag(MODEL, version.version, "source_run_id", run.info.run_id)
        return {"algorithm": params["algorithm"], "run_id": run.info.run_id,
                "registry_version": int(version.version), "model_uri": info.model_uri, **metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("algorithm", choices=["linear", "ridge"])
    parser.add_argument("--csv", type=Path, default=Path(__file__).parent / "data/titanic_train.csv")
    args = parser.parse_args()
    print(json.dumps(train(args.algorithm, args.csv)))
