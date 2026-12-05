import json

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F
from torch.utils.data import Dataset
from torchvision import transforms

from src.data.preprocess import TARGETS


def rgb_transform(size):
    return transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                               transforms.Normalize([.485,.456,.406], [.229,.224,.225])])


def depth_tensor(path, size):
    with Image.open(path) as image:
        raw = np.array(image, dtype=np.float32)
    valid = (raw > 0) & (raw <= 4000)
    values = torch.from_numpy(np.stack((np.where(valid, raw / 10_000, 0), valid)))
    return F.interpolate(values[None], (size, size), mode="nearest")[0]


class DishDataset(Dataset):
    def __init__(self, table, classes, size=224, with_depth=False):
        self.table = table.reset_index(drop=True)
        self.transform = rgb_transform(size)
        self.targets = torch.tensor(self.table[TARGETS].to_numpy(), dtype=torch.float32)
        self.labels = torch.tensor([[float(c in set(json.loads(items))) for c in classes]
                                    for items in self.table.ingredient_ids], dtype=torch.float32)
        self.size = size
        self.with_depth = with_depth

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        with Image.open(row.rgb_path) as image:
            rgb = self.transform(image.convert("RGB"))
        depth = depth_tensor(row.depth_path, self.size) if self.with_depth else torch.empty(0)
        return rgb, depth, self.labels[index], self.targets[index]
