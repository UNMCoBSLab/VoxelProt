"""Max pooling over the eight children of each parent."""
from torch import nn
from .inputsignal import pad_level


class MaxPool(nn.Module):
    def __init__(self, only_occupied=False):
        super().__init__()
        self.only_occupied = only_occupied

    def forward(self, input_signal, octree, depth):
        x = input_signal
        if self.only_occupied:
            x = pad_level(x, octree, depth, float("-inf"))
        x = x.view(-1, 8, x.shape[1]).max(dim=1).values
        return x if self.only_occupied else pad_level(x, octree, depth - 1)

    def padding(self, inputsignal, octree, depth, pading_val=0.0):
        return pad_level(inputsignal, octree, depth, pading_val)
