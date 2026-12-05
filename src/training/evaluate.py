import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from src.data.dataset import DishDataset
from src.data.preprocess import TARGETS
from src.models.multitask_model import MultiTaskModel
from src.settings import RGB_CHECKPOINT
from src.training.metrics import multilabel_metrics, regression_metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--checkpoint", type=Path, default=RGB_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=Path("experiments"))
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    train, test = (pd.read_csv(args.data / f"{s}.csv") for s in ("train", "test"))
    actual = test[TARGETS].to_numpy()
    mean = np.broadcast_to(train[TARGETS].mean().to_numpy(), actual.shape)
    baseline = pd.DataFrame([{"model": "train_mean", **regression_metrics(actual, mean)}])
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    baseline.to_csv(out / "baseline_results.csv", index=False)
    (out / "baseline_analysis.md").write_text(
        "# Baseline\n\nMean of the training split; evaluated on the independent test split.\n",
        encoding="utf-8",
    )
    if args.baseline_only:
        print(baseline.to_string(index=False))
        return
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MultiTaskModel(len(state["classes"]), pretrained=False).to(device).eval()
    model.load_state_dict(state["model"])
    labels, probs, predictions = [], [], []
    with torch.inference_mode():
        for images, _, labels_batch, _ in DataLoader(
            DishDataset(test, state["classes"], state.get("image_size", 224)), 16
        ):
            a, b = model(images.to(device))
            labels.append(labels_batch.numpy())
            probs.append(a.sigmoid().cpu().numpy())
            predictions.append((b.cpu() * state["scale"] + state["center"]).clamp_min(0).numpy())
    predicted = np.concatenate(predictions)
    results = pd.concat([baseline, pd.DataFrame([{"model": "efficientnet_b0",
        **regression_metrics(actual, predicted),
        **multilabel_metrics(np.concatenate(labels), np.concatenate(probs), state.get("threshold", .5))}])], ignore_index=True)
    results.to_csv(out / "evaluation_results.csv", index=False)
    per_dish = test[["dish_id", *TARGETS]].copy()
    for i, target in enumerate(TARGETS):
        per_dish[f"pred_{target}"] = predicted[:, i]
    for i, name in enumerate(state["classes"]):
        per_dish[f"prob_{name}"] = np.concatenate(probs)[:, i]
    per_dish.to_csv(out / "predictions.csv", index=False)
    print(results.to_string(index=False))


if __name__ == "__main__":
    main()
