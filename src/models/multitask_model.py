from pathlib import Path
import torch
from torch import nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights, resnet18, ResNet18_Weights
from src.models.rgbd_model import DepthEncoder

class MultiTaskModel(nn.Module):
    def __init__(self, n_classes, pretrained=True, backbone="efficientnet_b0", mode="rgb"):
        super().__init__()
        weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
        if pretrained:
            torch.hub.set_dir(str(Path(".cache/torch/hub").resolve()))
        self.mode = mode
        if backbone == "resnet18":
            base = resnet18(weights=ResNet18_Weights.DEFAULT if pretrained else None)
            self.features = nn.Sequential(*list(base.children())[:-2])
            dim = base.fc.in_features
        else:
            base = efficientnet_b0(weights=weights)
            self.features = base.features
            dim = base.classifier[1].in_features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.ingredient = nn.Linear(dim, n_classes)
        self.depth_encoder = DepthEncoder() if mode != "rgb" else None
        self.regression = nn.Sequential(nn.Linear(dim + (64 if self.depth_encoder else 0) +
            (n_classes if mode == "rgbd_ingredients" else 0), 256), nn.SiLU(), nn.Dropout(.2), nn.Linear(256, 5))
    def encode(self, x):
        return self.pool(self.features(x)).flatten(1)

    def forward(self, x, depth=None, return_embedding=False):
        z = self.encode(x)
        embedding = z
        logits = self.ingredient(z)
        z = torch.cat((z, self.depth_encoder(depth)), dim=1) if self.depth_encoder else z
        if self.mode == "rgbd_ingredients":
            z = torch.cat((z, logits.sigmoid()), dim=1)
        prediction = self.regression(z)
        return (logits, prediction, embedding) if return_embedding else (logits, prediction)
