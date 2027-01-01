"""Mean pooling over all padded rows of each individual tree."""

import torch
from torch import nn


class GlobalAvgPool(nn.Module):
    def forward(self, x, tree, depth):
        return torch.cat(
            [row.mean(dim=0, keepdim=True) for row in x.split(tree.lengths[depth])], dim=0
        )
