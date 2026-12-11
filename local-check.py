"""Real MLflow HTTP server + SQLite; verify FastAPI startup on champion 1→2→1."""
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

import httpx

ROOT = Path(__file__).resolve().parent
WORK = Path(sys.argv[1]).resolve()
WORK.mkdir(parents=True, exist_ok=True)
runtime = Path(tempfile.mkdtemp(prefix="registry-", dir=WORK))

with socket.socket() as reserved:
    reserved.bind(("127.0.0.1", 0))
    port = reserved.getsockname()[1]
uri = f"http://127.0.0.1:{port}"
os.environ["MLFLOW_TRACKING_URI"] = uri

with (runtime / "server.log").open("wb") as server_log:
    server = subprocess.Popen([
        sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1",
        "--port", str(port), "--workers", "1", "--backend-store-uri", "sqlite:///mlflow.db",
        "--serve-artifacts", "--artifacts-destination", (runtime / "artifacts").as_uri(),
    ], cwd=runtime, stdout=server_log, stderr=subprocess.STDOUT)
    try:
        for _ in range(90):
            if server.poll() is not None:
                raise RuntimeError(f"MLflow exited, see {runtime / 'server.log'}")
            try:
                if httpx.get(f"{uri}/health", timeout=2).is_success:
                    break
            except httpx.RequestError:
                pass
            time.sleep(1)
        else:
            raise TimeoutError(f"MLflow failed readiness; see {runtime / 'server.log'}")

        from fastapi.testclient import TestClient
        from mlflow.tracking import MlflowClient

        sys.path[:0] = [str(ROOT / "app"), str(ROOT / "training")]
        from main import app
        from train import EXPERIMENT, MODEL, train

        data = ROOT / "training/data/titanic_train.csv"
        sample = json.loads((ROOT / "sample.json").read_text(encoding="utf-8"))
        registry = MlflowClient(tracking_uri=uri)
        responses = []
        runs = []
        for phase, (expected, algorithm) in enumerate([(1, "linear"), (2, "ridge"), (1, None)], 1):
            if algorithm:
                result = train(algorithm, data)
                assert result["registry_version"] == expected
                assert registry.get_run(result["run_id"]).data.metrics["mae"] == result["mae"]
                runs.append(result)
            registry.set_registered_model_alias(MODEL, "champion", str(expected))
            with TestClient(app) as api:
                response = api.post("/infer", json=sample)
                assert response.status_code == 200, response.text
                body = response.json()
                assert body["registry_version"] == expected
                assert api.post("/predict", json=sample).json() == body
                assert api.post("/infer", json={**sample, "Age": None}).status_code == 200
                assert api.get("/health").json()["registry_version"] == expected
                responses.append({"stage": phase, **body})
        assert responses[0]["fare_estimate"] == responses[2]["fare_estimate"]
        assert responses[0]["fare_estimate"] != responses[1]["fare_estimate"]
        assert len(registry.search_runs([registry.get_experiment_by_name(EXPERIMENT).experiment_id])) == 2
        print(json.dumps({"tracking_uri": uri, "runtime": str(runtime), "runs": runs,
                          "responses": responses}, ensure_ascii=False, indent=2))
    finally:
        server.terminate()
        server.wait(timeout=20)
