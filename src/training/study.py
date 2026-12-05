"""Reproduce the controlled E1–E6 study with frozen pretrained RGB features."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.ensemble import RandomForestRegressor
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.data.dataset import DishDataset
from src.data.preprocess import TARGETS, inspect_image
from src.models.multitask_model import MultiTaskModel
from src.models.rgbd_model import DepthEncoder
from src.settings import INGREDIENT_COUNT
from src.training.metrics import regression_metrics, multilabel_metrics

ROOT = Path("data/processed")
OUT = Path("experiments/study")
VARIANTS = {
    "rgb": ("efficientnet_b0", 224, None, "rgb", "multi"),
    "mass_only": ("efficientnet_b0", 224, None, "rgb", "mass"),
    "calories_only": ("efficientnet_b0", 224, None, "rgb", "calories"),
    "paired_rgb": ("efficientnet_b0", 224, None, "paired_rgb", "multi"),
    "paired_rgbd": ("efficientnet_b0", 224, None, "rgbd", "multi"),
    "paired_rgbd_ingredients": ("efficientnet_b0", 224, None, "rgbd_ingredients", "multi"),
    "rgb_160": ("efficientnet_b0", 160, None, "rgb", "multi"),
    "rgb_top50": ("efficientnet_b0", 224, 50, "rgb", "multi"),
    "rgb_top75": ("efficientnet_b0", 224, 75, "rgb", "multi"),
    "resnet18": ("resnet18", 224, None, "rgb", "multi"),
}
PAIRED = ("paired_rgb", "rgbd", "rgbd_ingredients")


def paired_tables(tables):
    output = []
    for frame in tables:
        frame = frame.copy()
        frame["depth_path"] = frame.rgb_path.map(lambda file: str(Path(file).with_name("depth_raw.png")))
        ok = frame.depth_path.map(lambda file: inspect_image(Path(file), depth=True) is not None)
        output.append(frame[ok].reset_index(drop=True))
    return output


def frozen_features(backbone, size, tables, device, workers):
    digest = hashlib.sha256()
    for frame in tables:
        digest.update(frame[["dish_id", "rgb_path"]].to_csv(index=False).encode())
    path = OUT / f"features_{backbone}_{size}_{digest.hexdigest()[:12]}.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    with torch.random.fork_rng(devices=[]):
        model = MultiTaskModel(1, backbone=backbone).to(device).eval()
    result = []
    with torch.inference_mode():
        for frame in tables:
            chunks = []
            for images, _, _, _ in DataLoader(DishDataset(frame, [""], size), 32, num_workers=workers):
                chunks.append(model.pool(model.features(images.to(device))).flatten(1).cpu())
            result.append(torch.cat(chunks))
    torch.save(result, path)
    return result


class Head(nn.Module):
    def __init__(self, width, classes, mode, outputs):
        super().__init__()
        self.mode = mode
        self.ingredient = nn.Linear(width, len(classes))
        self.depth = DepthEncoder() if mode in ("rgbd", "rgbd_ingredients") else None
        size = width + (64 if self.depth else 0) + (len(classes) if mode == "rgbd_ingredients" else 0)
        self.regression = nn.Sequential(nn.Linear(size, 256), nn.SiLU(), nn.Dropout(.2), nn.Linear(256, outputs))

    def forward(self, rgb, depth):
        logits = self.ingredient(rgb)
        features = [rgb]
        if self.depth is not None:
            features.append(self.depth(depth))
        if self.mode == "rgbd_ingredients":
            features.append(logits.sigmoid())
        return logits, self.regression(torch.cat(features, dim=1))


def fit(name, variant, features, tables, meta, device, epochs, workers, depth_features):
    backbone, size, k, mode, task = variant
    classes = meta["ranked"][:k or INGREDIENT_COUNT]
    targets = [0] if task == "mass" else [1] if task == "calories" else list(range(5))
    loaders = []
    for index, (frame, features_split) in enumerate(zip(tables, features)):
        dataset = DishDataset(frame, classes, size)
        tensors = (features_split, dataset.labels, dataset.targets[:, targets])
        depth = depth_features[index] if mode in ("rgbd", "rgbd_ingredients") else torch.empty(len(frame), 0)
        loaders.append(DataLoader(TensorDataset(*tensors, depth), 32, shuffle=index == 0))
    labels = torch.tensor(tables[0][TARGETS].to_numpy()[:, targets], device=device, dtype=torch.float32)
    center = labels.mean(0)
    scale = labels.std(0, correction=0).clamp_min(1e-6)
    model = Head(features[0].shape[1], classes, mode, len(targets)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)
    log, best, stale = [], float("inf"), 0
    run = OUT / name
    run.mkdir(exist_ok=True)
    meta_run = dict(backbone=backbone, image_size=size, top_k=len(classes), mode=mode, task=task, epochs=epochs, seed=42, batch_size=32, depth_size=96)
    (run / "config.json").write_text(json.dumps(meta_run, indent=2), encoding="utf-8")

    def predict(loader):
        model.eval()
        outputs, probabilities = [], []
        with torch.inference_mode():
            for rgb, _, _, depth in loader:
                logits, estimate = model(rgb.to(device), depth.to(device))
                outputs.append((estimate * scale + center).clamp_min(0).cpu())
                probabilities.append(logits.sigmoid().cpu())
        return torch.cat(outputs).numpy(), torch.cat(probabilities).numpy()

    for epoch in range(epochs):
        model.train()
        losses = []
        for rgb, categories, nutrition, depth in loaders[0]:
            optimizer.zero_grad(set_to_none=True)
            logits, outputs = model(rgb.to(device), depth.to(device))
            loss = nn.functional.huber_loss(outputs, (nutrition.to(device) - center) / scale)
            if task == "multi":
                loss += nn.functional.binary_cross_entropy_with_logits(logits, categories.to(device))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        scheduler.step()
        estimates, _ = predict(loaders[1])
        score = float((np.abs(estimates - tables[1][TARGETS].to_numpy()[:, targets]) / scale.cpu().numpy()).mean())
        log.append(dict(epoch=epoch + 1, train_loss=np.mean(losses), normalized_val_mae=score))
        if score < best:
            best, stale = score, 0
            torch.save(dict(model=model.state_dict(), center=center.cpu(), scale=scale.cpu(),
                            classes=classes, config=meta_run), run / "best_model.pth")
        else:
            stale += 1
            if stale >= 5:
                break
    pd.DataFrame(log).to_csv(run / "training_log.csv", index=False)
    state = torch.load(run / "best_model.pth", map_location=device, weights_only=True)
    model.load_state_dict(state["model"])
    estimates, probabilities = predict(loaders[2])
    actual = tables[2][TARGETS].to_numpy()
    if task == "multi":
        metrics = regression_metrics(actual, estimates)
        metrics.update(multilabel_metrics(DishDataset(tables[2], classes).labels.numpy(), probabilities))
    else:
        error = estimates[:, 0] - actual[:, targets[0]]
        label = "mass" if task == "mass" else "calories"
        metrics = {f"{label}_mae": np.abs(error).mean(), f"{label}_rmse": np.sqrt(np.square(error).mean())}
    per_dish = tables[2][["dish_id", *TARGETS]].copy()
    for index, target in enumerate(targets):
        per_dish[f"pred_{TARGETS[target]}"] = estimates[:, index]
    per_dish.to_csv(run / "predictions.csv", index=False)
    return {"model": name, "n_test": len(actual), **metrics}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/rgbd_config.yaml"))
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    epochs = args.epochs if args.epochs is not None else config["epochs"]
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tables = [pd.read_csv(ROOT / f"{split}.csv") for split in ("train", "val", "test")]
    paired = paired_tables(tables)
    from src.data.dataset import depth_tensor
    paired_depth = [torch.stack([depth_tensor(path, 96) for path in frame.depth_path]) for frame in paired]
    meta = json.loads((ROOT / "classes.json").read_text(encoding="utf-8"))
    results = []
    versioned_features = {}
    for name, variant in VARIANTS.items():
        backbone, size, _, mode, _ = variant
        key = (backbone, size)
        if key not in versioned_features:
            versioned_features[key] = frozen_features(backbone, size, tables, device, args.workers)
        features = versioned_features[key]
        data = tables
        if mode in PAIRED:
            data = paired
            features = [tensor[frame.dish_id.isin(pair.dish_id).to_numpy()] for tensor, frame, pair in zip(features, tables, paired)]
        torch.manual_seed(42)
        row = fit(name, variant, features, data, meta, device, epochs, args.workers, paired_depth)
        results.append(row)
        pd.DataFrame(results).to_csv(OUT / "comparison.csv", index=False)
        print(row, flush=True)
    train, _, test = tables
    actual = test[TARGETS].to_numpy()
    mean = np.broadcast_to(train[TARGETS].mean().to_numpy(), actual.shape)
    features = versioned_features[("efficientnet_b0", 224)]
    forest = RandomForestRegressor(n_estimators=100, min_samples_leaf=2, random_state=42, n_jobs=4)
    forest.fit(features[0], train[TARGETS])
    predictions = forest.predict(features[2])
    results.extend([{"model": "train_mean", "n_test": len(test), **regression_metrics(actual, mean)},
                    {"model": "random_forest", "n_test": len(test), **regression_metrics(actual, predictions)}])
    pd.DataFrame(results).to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame(results[-2:]).to_csv(OUT / "baseline_results.csv", index=False)
    import joblib
    joblib.dump(forest, OUT / "random_forest.joblib")
    (OUT / "random_forest_config.json").write_text(json.dumps(forest.get_params(), indent=2), encoding="utf-8")
    print(pd.DataFrame(results)[["model", "mass_mae", "calories_mae"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
