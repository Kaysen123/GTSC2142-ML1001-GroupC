"""Train the RGB model from a verified Nutrition5k split."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import DishDataset
from src.data.preprocess import TARGETS
from src.models.multitask_model import MultiTaskModel
from src.models.losses import MultiTaskLoss
from src.settings import RGB_MODEL_DIR
from src.training.metrics import multilabel_metrics, regression_metrics


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False


def loader(dataset, batch, workers, shuffle=False):
    return DataLoader(dataset, batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=torch.cuda.is_available(), persistent_workers=workers > 0)


def run(config, out, root, validation_only=False):
    seed_all(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config["mixed_precision"] and device.type == "cuda"
    meta = json.loads((root / "classes.json").read_text(encoding="utf-8"))
    top_k = config.get("top_k", meta["default_k"])
    if not isinstance(top_k, int) or not 1 <= top_k <= len(meta["ranked"]):
        raise ValueError(f"top_k must be between 1 and {len(meta['ranked'])}")
    classes = meta["ranked"][:top_k]
    train, val = [pd.read_csv(root / f"{split}.csv") for split in ("train", "val")]
    assert not set(train.dish_id) & set(val.dish_id)
    assert not set(train.group_id) & set(val.group_id)
    data = [DishDataset(frame, classes, config["image_size"]) for frame in (train, val)]
    train_loader = loader(data[0], config["batch_size"], config["workers"], shuffle=True)
    validation_loader = loader(data[1], config["batch_size"], config["workers"])
    model = MultiTaskModel(len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, config["epochs"])
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    criterion = MultiTaskLoss(config["loss_weights"])
    center = data[0].targets.mean(0).to(device)
    scale = data[0].targets.std(0, correction=0).to(device).clamp_min(1e-6)
    out.mkdir(parents=True, exist_ok=True)
    split_hashes = {split: hashlib.sha256((root / f"{split}.csv").read_bytes()).hexdigest()
                    for split in ("train", "val", "test")}
    run_info = {**config, "top_k": top_k, "device": str(device), "effective_amp": use_amp, "split_sha256": split_hashes,
                "numpy": np.__version__, "torch": str(torch.__version__), "data_path": root.as_posix()}
    (out / "config.json").write_text(json.dumps(run_info, indent=2), encoding="utf-8")
    rows, best, stale = [], float("inf"), 0
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        train_loss = 0.
        for images, _, labels, targets in train_loader:
            images, labels, targets = (item.to(device, non_blocking=True) for item in (images, labels, targets))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=use_amp):
                logits, estimate = model(images)
                loss = criterion(logits, estimate, labels, (targets-center)/scale)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            train_loss += loss.item() * len(images)
        scheduler.step()
        model.eval()
        actual, predicted, gold_labels, probabilities = [], [], [], []
        with torch.inference_mode():
            for images, _, labels, targets in validation_loader:
                logits, estimate = model(images.to(device))
                actual.append(targets.numpy())
                predicted.append((estimate*scale + center).clamp_min(0).cpu().numpy())
                gold_labels.append(labels.numpy())
                probabilities.append(logits.sigmoid().cpu().numpy())
        metrics = {**regression_metrics(np.concatenate(actual), np.concatenate(predicted)),
                   **multilabel_metrics(np.concatenate(gold_labels), np.concatenate(probabilities)),
                   "epoch": epoch, "train_loss": train_loss / len(train)}
        score = metrics["mass_mae"] + metrics["calories_mae"] / 10
        metrics["selection_score"] = score
        rows.append(metrics)
        print(f"epoch {epoch} val weight MAE={metrics['mass_mae']:.2f} g "
              f"calorie MAE={metrics['calories_mae']:.2f} kcal F1={metrics['micro_f1']:.3f}", flush=True)
        if score < best:
            best, stale = score, 0
            payload = dict(model=model.state_dict(), classes=classes, names=meta["names"],
                           center=center.cpu(), scale=scale.cpu(), epoch=epoch,
                           image_size=config["image_size"])
            pending = out / "best_model.tmp"
            torch.save(payload, pending)
            pending.replace(out / "best_model.pth")
        else:
            stale += 1
        pd.DataFrame(rows).to_csv(out / "training_log.csv", index=False)
        if stale >= config["patience"]:
            break
    if not validation_only:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        data = pd.DataFrame(rows).set_index("epoch")
        data[["train_loss", "micro_f1"]].plot(ax=axes[0], marker="o")
        data[["mass_mae", "calories_mae"]].plot(ax=axes[1], marker="o")
        fig.tight_layout()
        fig.savefig(out / "training_curves.png")
        plt.close(fig)
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/rgb_config.yaml"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--out", type=Path, default=RGB_MODEL_DIR)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--loss-weights", type=float, nargs=4)
    parser.add_argument("--tune", action="store_true", help="Select loss weights on validation with short runs")
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    for key in ("epochs", "batch_size", "workers", "loss_weights", "top_k"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.tune:
        results = []
        for index, weights in enumerate(config["loss_weight_candidates"]):
            trial = {**config, "epochs": config["tuning_epochs"], "loss_weights": weights}
            score = run(trial, args.out.parent / "rgb_tuning" / f"trial_{index}", args.data, validation_only=True)
            results.append({"weights": weights, "validation_score": score})
        winner = min(results, key=lambda result: result["validation_score"])
        config["loss_weights"] = winner["weights"]
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "tuning.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    while True:
        try:
            run(config, args.out, args.data)
            return
        except torch.cuda.OutOfMemoryError:
            if config["batch_size"] > 2:
                config["batch_size"] = max(2, config["batch_size"] // 2)
            elif config["image_size"] > 160:
                config["image_size"] = 160
            else:
                raise
        torch.cuda.empty_cache()
        print(f"Retrying after CUDA OOM: batch={config['batch_size']} size={config['image_size']}", flush=True)


if __name__ == "__main__":
    main()
