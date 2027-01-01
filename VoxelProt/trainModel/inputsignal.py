"""Read the surface features and pad to the full octree level."""
from torch import nn


def pad_level(x, tree, depth, value=0.0):
    """Allocate on the input device. Rows follow the stored occupancy mask."""
    mask = tree.label[depth] >= 0
    size = (mask.shape[0], x.shape[1])
    padded = x.new_zeros(size) if value == 0.0 else x.new_full(size, value)
    padded[mask] = x
    return padded


class InputSignal(nn.Module):
    def __init__(self, only_occupied=False):
        super().__init__()
        self.only_occupied = only_occupied

    def forward(self, octree):
        x = octree.get_input_signal()
        return x if self.only_occupied else pad_level(x, octree, octree.depth)

    def padding(self, input_signal, octree, depth, pading_val=0.0):
        # Retain the original public keyword spelling.
        return pad_level(input_signal, octree, depth, pading_val)
