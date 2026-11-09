
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from omegaconf import OmegaConf

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score
)

from models.baselines import FeatureModel

def evaluate_model(model, loader, targets):
    #Evaluate each target using only its available labels
    model.eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for batch in loader:
            logits = model(batch)
            all_logits.append(logits.cpu())
            all_labels.append(batch["y"].cpu())

    logits = torch.cat(all_logits).numpy()
    labels = torch.cat(all_labels).numpy()

    results = {}

    # Convert logits to probabilities.
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(logits, -500, 500)))

    for i, target in enumerate(targets):
        mask = ~np.isnan(labels[:, i])

        y_true = labels[mask, i]
        y_prob = probabilities[mask, i]
        y_pred = (y_prob >= 0.5).astype(int)

        if len(y_true) == 0:
            results[target] = {
                "AUROC": np.nan,
                "AUPRC": np.nan,
                "F1": np.nan,
                "N": 0,
            }
            continue

        if len(np.unique(y_true)) == 2:
            auc = roc_auc_score(y_true, y_prob)
            auprc = average_precision_score(y_true, y_prob)
        else:
            auc = np.nan
            auprc = np.nan

        f1 = f1_score(y_true, y_pred, zero_division=0)

        results[target] = {
            "AUROC": auc,
            "AUPRC": auprc,
            "F1": f1,
            "N": len(y_true),
        }

    return results


def train_model(model, train_loader, epochs=10):
    optimizer = torch.optim.Adam(model.param_groups())

    for epoch in range(epochs):
        model.train()

        for batch in train_loader:
            labels = batch["y"].to(model.device)
            mask = ~torch.isnan(labels)

            if not mask.any():
                continue

            optimizer.zero_grad()
            logits = model(batch)

            loss = nn.functional.binary_cross_entropy_with_logits(
                logits[mask], labels[mask]
            )

            loss.backward()
            optimizer.step()

    return model


if __name__ == "__main__":

    from itertools import product

    data_dir = Path("data/classification")
    train = pd.read_csv(data_dir / "train.csv")
    val = pd.read_csv(data_dir / "val.csv")

    targets = ["CYP2D6_is_TDI", "CYP3A4_is_TDI"]

    hidden_dimensions = [512, 1024]
    layer_counts = [2, 3]
    dropout_rates = [0.2, 0.4]
    learning_rates = [0.001, 0.0001]

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    for hidden_dim, num_layers, dropout, lr in product(
        hidden_dimensions,
        layer_counts,
        dropout_rates,
        learning_rates,
    ):

        print("\n" + "=" * 60)
        print(
            f"Hidden dimension: {hidden_dim} | "
            f"Layers: {num_layers} | "
            f"Dropout: {dropout} | "
            f"Learning rate: {lr}"
        )

        morgan_cfg = OmegaConf.create({
            "featurizers": ["morgan"],
            "morgan": {
                "radius": 2,
                "n_bits": 2048,
                "use_counts": True,
            },
            "feature_workers": 4,
            "readout_lr": lr,
            "scaling": "quantile",
        })

        readout_cfg = OmegaConf.create({
            "type": "mlp",
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "dropout": dropout,
        })

        model = FeatureModel(
            morgan_cfg,
            readout_cfg,
            n_targets=len(targets),
            data_dir=data_dir,
            device=device,
        )

        model.fit_preprocessing(train)

        train_loader = model.loader(
            train, targets, batch_size=32, shuffle=True
        )

        val_loader = model.loader(
            val, targets, batch_size=32, shuffle=False
        )

        model = train_model(
            model,
            train_loader,
            epochs=10,
        )

        val_results = evaluate_model(
            model, val_loader, targets
        )

        print("\nValidation results:")

        for target, metrics in val_results.items():
            print(
                f"{target}: "
                f"AUROC={metrics['AUROC']:.4f}, "
                f"AUPRC={metrics['AUPRC']:.4f}, "
                f"F1={metrics['F1']:.4f}, "
                f"N={metrics['N']}"
            )

