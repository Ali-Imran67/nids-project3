"""Train 16 candidates, select by validation F1 and test the winner once."""
import copy
import json
from itertools import product
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.pytorch

import pandas as pd
import torch
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from ml.data_loader import load_and_split_data

SEED = 42
GRID = dict(width=[64, 128], lr=[0.001, 0.003], batch=[128, 256], dropout=[0.1, 0.2])
EPOCHS = 30
PATIENCE = 5


def dataset(x, y, scaler):
    features = torch.tensor(scaler.transform(x), dtype=torch.float32)
    targets = torch.tensor(y.to_numpy(), dtype=torch.float32).reshape(-1, 1)
    if not torch.isfinite(features).all():
        raise ValueError("Expected finite network flow features")
    return TensorDataset(features, targets)


def network(inputs, width, dropout):
    return nn.Sequential(
        nn.Linear(inputs, width), nn.ReLU(), nn.Dropout(dropout),
        nn.Linear(width, 32), nn.ReLU(), nn.Linear(32, 1)
    )


@torch.no_grad()
def evaluate(model, data, loss_fn):
    # Exported PT2 graphs already have dropout disabled and cannot switch modes.
    if isinstance(model, nn.Sequential):
        model.eval()
    x, y = data.tensors
    logits = model(x)
    predicted = (logits >= 0).int().numpy().ravel()
    actual = y.numpy().ravel()
    scores = dict(loss=loss_fn(logits, y).item(),
                  f1=float(f1_score(actual, predicted, zero_division=0)),
                  precision=float(precision_score(actual, predicted, zero_division=0)),
                  recall=float(recall_score(actual, predicted, zero_division=0)))
    return scores, predicted


def fit(train, val, width, lr, batch, dropout, loss_fn):
    torch.manual_seed(SEED)
    model = network(train.tensors[0].shape[1], width, dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loader = DataLoader(train, batch_size=batch, shuffle=True)
    history = []
    best = None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for x, y in loader:
            optimizer.zero_grad()
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            optimizer.step()

        # Compare both losses at the same weights with dropout disabled.
        training, _ = evaluate(model, train, loss_fn)
        validation, _ = evaluate(model, val, loss_fn)
        metrics = {"train_loss": training["loss"],
                   **{"val_" + k: v for k, v in validation.items()}}
        mlflow.log_metrics(metrics, step=epoch)
        history.append(dict(epoch=epoch, **metrics))
        key = (validation["f1"], -validation["loss"])
        if best is None or key > best[0]:
            best = key, epoch, copy.deepcopy(model)
        elif epoch - best[1] >= PATIENCE:
            break
    key, epoch, model = best
    mlflow.log_metrics(dict(best_val_f1=key[0], best_epoch=epoch))
    frame = pd.DataFrame(history)
    mlflow.log_text(frame.to_csv(index=False), "epochs.csv")
    ax = frame.plot(x="epoch", y=["train_loss", "val_loss"], ylabel="Weighted BCE")
    ax.axvline(epoch, color="gray", linestyle=":", label="Selected epoch")
    ax.legend()
    mlflow.log_figure(ax.figure, "loss.png")
    plt.close(ax.figure)
    return key, epoch, model, history


def main():
    torch.set_num_threads(2)
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("NIDS Project 3 - 16 trials")
    x, test_x, y, test_y, names = load_and_split_data()
    x, val_x, y, val_y = train_test_split(x, y, test_size=0.2, stratify=y, random_state=SEED)
    scaler = StandardScaler().fit(x)
    train = dataset(x, y, scaler)
    val = dataset(val_x, val_y, scaler)
    weight = float((y == 0).sum() / y.sum())
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight]))
    preprocessing = dict(features=names, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist())
    sizes = dict(train=len(train), validation=len(val), test=len(test_y))
    runs = []
    winner = None
    for width, lr, batch, dropout in product(*GRID.values()):
        with mlflow.start_run(run_name=f"MLP-{width}-lr{lr}-b{batch}-d{dropout}") as run:
            params = dict(width=width, lr=lr, batch=batch, dropout=dropout)
            mlflow.log_params(dict(**params, **sizes, seed=SEED,
                                   max_epochs=EPOCHS, patience=PATIENCE, pos_weight=weight,
                                   features=len(names), optimizer="Adam", loss="BCEWithLogitsLoss"))
            mlflow.log_dict(preprocessing, "scaler.json")
            key, epoch, model, history = fit(train, val, width, lr, batch, dropout, loss_fn)
            row = dict(run_id=run.info.run_id, **params, epoch=epoch, val_f1=key[0],
                       val_loss=-key[1], epochs_run=len(history))
            print(row, flush=True)
            runs.append(row)
            if winner is None or key > winner[0]:
                winner = key, row, model, history

    _, best, model, history = winner
    with mlflow.start_run(run_id=best["run_id"]):
        mlflow.set_tag("selected_by", "validation F1")
        example = train.tensors[0][:4].numpy()
        info = mlflow.pytorch.log_model(model, name="network", serialization_format="pt2", input_example=example,
                                        pip_requirements=["torch==" + torch.__version__.split("+")[0]])
        restored = mlflow.pytorch.load_model(info.model_uri)
        torch.testing.assert_close(restored(torch.from_numpy(example)), model(torch.from_numpy(example)))
        test = dataset(test_x, test_y, scaler)
        scores, predicted = evaluate(restored, test, loss_fn)
        matrix = confusion_matrix(test_y, predicted).tolist()
        mlflow.log_metrics({"test_" + k: v for k, v in scores.items()})
        mlflow.log_dict({"matrix": matrix}, "confusion.json")
        runs_csv = pd.DataFrame(runs).to_csv(index=False)
        mlflow.log_text(runs_csv, "runs.csv")
        Path("data/pytorch_runs.csv").write_text(runs_csv, newline="")
        pd.DataFrame(history).to_csv("data/pytorch_epochs.csv", index=False)
        report = dict(best=best, runs=runs, history=history, test=scores, matrix=matrix,
                      sizes=sizes, features=len(names), model_uri=info.model_uri)
        Path("static/project3.json").write_text(json.dumps(report, indent=2, allow_nan=False))
        print(scores, matrix)


if __name__ == "__main__":
    main()
