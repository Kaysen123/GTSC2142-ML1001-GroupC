from torch import nn
from torch.nn import functional as F


class MultiTaskLoss(nn.Module):
    def __init__(self, weights=(1., 1., 1., 1.)):
        super().__init__()
        self.weights = weights

    def forward(self, logits, prediction, labels, targets):
        ingredient = F.binary_cross_entropy_with_logits(logits, labels)
        regression = F.huber_loss(prediction, targets, reduction="none")
        return sum(weight * loss for weight, loss in zip(self.weights, (
            ingredient, regression[:, 0].mean(), regression[:, 1].mean(), regression[:, 2:].mean(),
        )))
