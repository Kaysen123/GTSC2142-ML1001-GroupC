from torch import nn


class DepthEncoder(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(2, 16, 5, stride=2, padding=2), nn.BatchNorm2d(16), nn.SiLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.SiLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.SiLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
        )
