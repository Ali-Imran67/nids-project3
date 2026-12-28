# Project 3 | PyTorch and MLflow

We classify CIC-IDS2017 network flows as benign or attack. Project 1 ingests the c01dsnap/CIC-IDS2017 training split from the Hugging Face Datasets Server rows API. Project 3 reuses Project 2's SQLite snapshot and outer split. It trains a weighted neural classifier, compares 16 configurations, and presents the selected model's results alongside the existing dashboard.

## Windows demo

Use PowerShell in the repository root. Install once with Python 3.13. Team ZIP users should follow TeamPlan.md to restore the bundled tracking snapshot and skip training. For a clone without the snapshot, train to generate local artifacts.

    py -3.13 -m venv .venv
    .\.venv\Scripts\python -m pip install -r pytorch/requirements.txt
    .\.venv\Scripts\python -m pytorch.train

Training writes data/pytorch_runs.csv, data/pytorch_epochs.csv and static/project3.json. It updates the selected run ID. The original local checkout already has the model. Keep mlruns and mlflow.db together in that folder. Moving the checkout can break absolute artifact paths, so retrain after moving. Training uses the bundled database and needs no API token.

In separate terminals from the same directory run

    .\.venv\Scripts\mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
    .\.venv\Scripts\python -m uvicorn main:app --port 8050

Open http://127.0.0.1:5000 and select **NIDS Project 3 - 16 trials**. Compare the 16 runs by best_val_f1. Open the winner, inspect its linked network model, scaler.json, epochs.csv, loss.png, runs.csv and confusion.json. The earlier four-run experiment remains under **NIDS Project 3 - final grid**. Both searches used the same split and tested only their validation winner. The second evaluation repeats the first on the same data.

Open http://127.0.0.1:8050/static/project3.html for results. The web dashboard reads a published snapshot. Vercel only needs the existing FastAPI application and static assets. Keep training, tracking and live inference local.

    .\.venv\Scripts\python -m pytorch.predict --row 0
    .\.venv\Scripts\python -m pytorch.predict --row 3

## Viva walkthrough

1. **Data and model.** ml/data_loader.py drops flow ID, label, target and a duplicate header column. From 28,420 flows we hold out 5,684 for testing and split the remainder into 18,188 training and 4,548 validation rows. Both splits preserve class proportions with seed 42. StandardScaler learns only from training. TensorDataset pairs features with binary targets. DataLoader shuffles training batches of 128 or 256. For the winner, [256,77] becomes [256,64] through Linear, ReLU and dropout, then [256,32] through Linear and ReLU, then [256,1] logits. Weighted BCEWithLogitsLoss combines sigmoid and binary cross entropy stably. Training negatives divided by positives sets the attack weight. The sigmoid score is not a calibrated probability.
2. **Training.** pytorch/train.py clears accumulated gradients, computes logits and loss, backpropagates gradients, then lets Adam update weights. Evaluation disables dropout with eval() and gradient tracking with no_grad(). The exported PT2 model already has inference behavior fixed.
3. **Tuning.** Compare 64 versus 128 first-layer units for capacity and 0.001 versus 0.003 Adam learning rates for update size. Compare dropout of 10% and 20% for regularization and batches of 128 and 256 for update frequency. Hold the second layer at 32. Stop after five epochs without better validation F1 or a tie with lower loss, up to 30 epochs. Restore the best checkpoint. Sixteen combinations, one seed each.
4. **Tracking.** Run a10a5af12df54a6d9d237f73bfd0d328 matched the original four-run winner with batch size 256, dropout 20%, width 64, rate 0.003, epoch 28, validation F1 96.57%. pytorch/predict.py loads the logged scaler and PT2 model, then verifies the layer trace produces the same logit. Use the latest CSV after retraining.
5. **Results.** Test F1 95.51%, precision 92.49%, recall 98.72%. Of 1,098 attacks, 1,084 were caught and 14 missed. There were 88 false alarms and 4,498 true negatives. From epoch 25 to 26 training loss fell while validation loss rose slightly. Validation recovered at 28, so there is no clear sustained overfitting onset. Both losses rose at 29. Dropout, early stopping and checkpoint selection limit overfitting. A random flow split does not measure generalization to future traffic or unseen networks.

Repository https://github.com/Ali-Imran67/nids-project3
