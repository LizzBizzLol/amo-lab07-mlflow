import argparse
import json

from mlflow.tracking import MlflowClient

parser = argparse.ArgumentParser()
parser.add_argument("version", type=int, choices=[1, 2])
args = parser.parse_args()
client = MlflowClient()
client.set_registered_model_alias("titanic-fare", "champion", str(args.version))
selected = client.get_model_version_by_alias("titanic-fare", "champion")
print(json.dumps({"alias": "champion", "registry_version": int(selected.version),
                  "run_id": selected.run_id or selected.tags.get("source_run_id")}))
