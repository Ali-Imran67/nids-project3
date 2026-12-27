"""Load the selected MLflow model and classify one held-out flow."""
import argparse
import json
from pathlib import Path

import mlflow
import mlflow.pytorch
import torch

from ml.data_loader import load_and_split_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--row", type=int, default=0)
    row = parser.parse_args().row
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    report = json.loads(Path("static/project3.json").read_text())
    run_id = report["best"]["run_id"]
    scaler = mlflow.artifacts.load_dict(f"runs:/{run_id}/scaler.json")
    model = mlflow.pytorch.load_model(report["model_uri"])
    _, x, _, y, _ = load_and_split_data()
    if not 0 <= row < len(x):
        parser.error(f"Choose a row from 0 to {len(x)-1}")
    values = x[scaler["features"]].iloc[[row]].to_numpy(dtype=float)
    batch = torch.tensor((values - scaler["mean"]) / scaler["scale"], dtype=torch.float32)
    with torch.no_grad():
        print("Input", tuple(batch.shape))
        from pytorch.train import network
        trace = network(batch.shape[1], report["best"]["width"], report["best"].get("dropout", 0.2)).eval()
        trace.load_state_dict(model.state_dict())
        result = model(batch)
        for layer in trace:
            batch = layer(batch)
            print(layer, tuple(batch.shape))
        torch.testing.assert_close(batch, result)
        score = result.sigmoid().item()
    labels = ["BENIGN", "ATTACK"]
    print("Run", run_id, "Test row", row)
    print("Attack score", round(score, 6), "Prediction", labels[int(score >= 0.5)],
          "Actual", labels[int(y.iloc[row])])


if __name__ == "__main__":
    main()
