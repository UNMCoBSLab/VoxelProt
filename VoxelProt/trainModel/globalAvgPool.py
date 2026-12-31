"""Original single-tree mean, including the empty rows of the padded level."""
from torch import nn
from .inputsignal import pad_level


class GlobalAvgPool(nn.Module):
    def __init__(self, only_occupied=False):
        super().__init__()
        self.only_occupied = only_occupied

    def forward(self, input_signal, octree, depth=2):
        x = input_signal
        if self.only_occupied:
            x = pad_level(x, octree, depth)
        return x.mean(dim=0, keepdim=True)

    def padding(self, inputsignal, octree, depth, pading_val=0.0):
        return pad_level(inputsignal, octree, depth, pading_val)
