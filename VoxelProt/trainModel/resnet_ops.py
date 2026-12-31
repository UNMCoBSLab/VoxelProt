"""Frame-local convolution data for the 16-channel VoxelProt ResNet.

The published model sees one octree per forward pass. Save only the indexing
information for its two depths. The original weight Parameters and BatchNorm
modules stay on the model, with the same names and shapes as the checkpoint.
"""
import torch


class _Stencil:
    """A row-major gather with zero padding, shared by blocks at the same depth."""

    def __init__(self, neighbours, kernel):
        self.n = neighbours.shape[0]
        self.identity = False
        if kernel == 1:
            # Test the actual center column before using the direct matrix product.
            middle = neighbours.shape[1] // 2
            neighbours = neighbours[:, middle:middle + 1]
            rows = torch.arange(self.n, dtype=neighbours.dtype, device=neighbours.device)
            self.identity = torch.equal(neighbours[:, 0], rows)
        if self.identity:
            return

        flat = neighbours.reshape(-1).long()
        self.invalid = flat.lt(0)
        self.indices = flat.clamp_min(0)
        # Keep exactly the same scatter order as buffer[neigh >= 0].
        self.valid = (~self.invalid).nonzero(as_tuple=False).flatten()
        self.sources = flat.index_select(0, self.valid)

    def gather(self, x):
        if self.identity:
            return x.contiguous()
        columns = x.index_select(0, self.indices)
        columns.masked_fill_(self.invalid[:, None], 0)
        return columns.view(self.n, -1)

    def scatter(self, columns, x):
        dx = torch.zeros_like(x)
        if self.identity:
            return dx.add_(columns)
        values = columns.view(-1, x.shape[1]).index_select(0, self.valid)
        return dx.scatter_add_(0, self.sources[:, None].expand_as(values), values)


class _ResNetConv(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weights, stencil):
        ctx.save_for_backward(x, weights)
        ctx.stencil = stencil
        return torch.mm(stencil.gather(x), weights.flatten(0, 1))

    @staticmethod
    def backward(ctx, grad):
        x, weights = ctx.saved_tensors
        dx = dw = None
        if ctx.needs_input_grad[0]:
            columns = torch.mm(grad, weights.flatten(0, 1).t())
            dx = ctx.stencil.scatter(columns, x)
        if ctx.needs_input_grad[1]:
            dw = torch.zeros_like(weights)
            dw.flatten(0, 1).addmm_(ctx.stencil.gather(x).t(), grad)
        return dx, dw, None


class ResNetInput:
    """A transient view. No extra attributes are assigned to the underlying octree."""

    def __init__(self, tree):
        self.tree = tree
        self._stencils = {}

    def __getattr__(self, name):
        return getattr(self.tree, name)

    def convolve(self, layer, x, depth):
        # Retain the original chunking and dtype path outside the paper settings.
        if (layer.stride != 1 or layer.only_occupied or layer.kernel not in (1, 3)
                or x.ndim != 2 or not x.shape[0] or x.shape[1] != layer.in_channels
                or x.dtype != torch.float32 or layer.weights.dtype != torch.float32
                or x.numel() * layer.kernel ** 3 > layer.max_buffer):
            return None
        key = (depth, layer.kernel)
        if key not in self._stencils:
            neighbours = self.tree.get_neigh(depth, False)
            if (neighbours.ndim != 2 or neighbours.shape != (x.shape[0], 27)
                    or neighbours.device != x.device):
                return None
            self._stencils[key] = _Stencil(neighbours, layer.kernel)
        return _ResNetConv.apply(x, layer.weights, self._stencils[key])
