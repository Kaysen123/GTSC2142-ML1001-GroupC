"""Fit the product's confidence and feature thresholds using train and validation only."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader

from src.data.dataset import DishDataset
from src.models.multitask_model import MultiTaskModel
from src.settings import RGB_CHECKPOINT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=RGB_CHECKPOINT)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MultiTaskModel(len(checkpoint["classes"]), pretrained=False).to(device).eval()
    model.load_state_dict(checkpoint["model"])

    @torch.inference_mode()
    def collect(split):
        frame = pd.read_csv(args.data / f"{split}.csv")
        dataset = DishDataset(frame, checkpoint["classes"], checkpoint.get("image_size", 224))
        embeddings, scores = [], []
        for rgb, _, _, _ in DataLoader(dataset, 32):
            logit, _, embedding = model(rgb.to(device), return_embedding=True)
            embeddings.append(embedding.cpu())
            scores.append(logit.sigmoid().cpu())
        return torch.cat(embeddings), torch.cat(scores), dataset.labels.numpy()

    train, _, _ = collect("train")
    validation, scores, labels = collect("val")
    center, scale = train.mean(0), train.std(0).clamp_min(.01)
    distances = ((validation - center) / scale).square().mean(1)
    classification = float(max(np.linspace(.1, .8, 36),
        key=lambda threshold: f1_score(labels, scores.numpy() >= threshold, average="micro", zero_division=0)))
    confidence_limit = scores.max(1).values.quantile(.05).item()
    embedding_limit = distances.quantile(.95).item()
    checkpoint.update(threshold=classification, confidence_limit=confidence_limit,
                      embedding_limit=embedding_limit, embedding_center=center, embedding_scale=scale)
    pending = args.checkpoint.with_suffix(".tmp")
    torch.save(checkpoint, pending)
    pending.replace(args.checkpoint)
    details = dict(n_validation=len(validation), threshold=classification, confidence_limit=confidence_limit,
                   embedding_limit=embedding_limit, accepted=int(((distances <= embedding_limit) &
                   (scores.max(1).values >= confidence_limit)).sum()))
    (args.checkpoint.parent / "calibration.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    print(details)


if __name__ == "__main__":
    main()
