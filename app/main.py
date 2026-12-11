import os
from contextlib import asynccontextmanager
from typing import Annotated, Literal

import mlflow
import mlflow.sklearn
import pandas as pd
from fastapi import FastAPI
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, Field

MODEL = os.getenv("MLFLOW_MODEL_NAME", "titanic-fare")
ALIAS = "champion"
MODEL_URI = f"models:/{MODEL}@{ALIAS}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
    client = MlflowClient()
    selected = client.get_model_version_by_alias(MODEL, ALIAS)
    model = mlflow.sklearn.load_model(MODEL_URI)
    if client.get_model_version_by_alias(MODEL, ALIAS).version != selected.version:
        raise RuntimeError("Champion changed during startup; retry deployment")
    app.state.model = model
    app.state.version = int(selected.version)
    yield


app = FastAPI(title="Titanic Fare Registry Inference", version="v4.0", lifespan=lifespan)


class Passenger(BaseModel):
    model_config = {"extra": "forbid"}
    Pclass: Literal[1, 2, 3]
    Sex: Literal["female", "male"]
    Age: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    SibSp: Annotated[int, Field(ge=0)]
    Parch: Annotated[int, Field(ge=0)]


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "registry_version": app.state.version}


@app.post("/infer")
@app.post("/predict", include_in_schema=False)
def infer(passenger: Passenger) -> dict:
    features = pd.DataFrame([passenger.model_dump()]).astype({"Age": "float64"})
    fare = float(app.state.model.predict(features)[0])
    return {"model_version": "v4.0", "variant": "titanic-fare", "fare_estimate": round(fare, 2),
            "registry_version": app.state.version, "model_alias": ALIAS}
