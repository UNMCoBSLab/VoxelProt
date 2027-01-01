"""Inference layers for the 16-channel depth-four VoxelProt checkpoint."""

import torch
from torch import nn


class OctreeConv(nn.Module):
    """Share neighborhood indices across blocks while retaining each original GEMM shape."""

    def __init__(
        self,
        in_channels,
        out_channels,
        kernel=3,
        stride=1,
        only_occupied=False,
        max_buffer=int(8e8),
    ):
        super().__init__()
        if stride != 1 or only_occupied or kernel not in (1, 3):
            raise ValueError("Detection requires stride 1, padded nodes and kernel 1 or 3.")
        self.kernel = kernel
        self.weights = nn.Parameter(torch.empty(kernel**3, in_channels, out_channels))
        self.max_buffer = max_buffer
        nn.init.xavier_uniform_(self.weights)

    def forward(self, x, tree, depth):
        ns = tree.neighs[depth]
        if x.shape != (len(ns), self.weights.shape[1]):
            raise ValueError("Incorrect number of rows or input channels.")
        sizes = tree.lengths[depth]
        weight = self.weights.flatten(0, 1)
        if self.kernel == 1:
            # Verify the center before skipping the original 1 x 1 gather.
            if depth not in tree.identity_center:
                rows = torch.arange(len(ns), device=x.device, dtype=ns.dtype)
                tree.identity_center[depth] = torch.equal(ns[:, ns.size(1) // 2], rows)
            if tree.identity_center[depth]:
                return torch.cat([torch.mm(row, weight) for row in x.split(sizes)], 0)
            ns = ns[:, ns.size(1) // 2 : ns.size(1) // 2 + 1]
        key = (depth, self.kernel)
        if key not in tree.stencils:
            flat = ns.reshape(-1).long()
            tree.stencils[key] = (flat.clamp_min(0), flat < 0)
        idx, missing = tree.stencils[key]
        # A bounded group of points is merged. Rows remain contiguous per view.
        columns = x.index_select(0, idx)
        columns.masked_fill_(missing[:, None], 0.0)
        columns = columns.view(len(ns), -1)
        return torch.cat([torch.mm(row, weight) for row in columns.split(sizes)], 0)


class PerOctreeNorm1d(nn.BatchNorm1d):
    """Use the original BatchNorm kernel on each tree, in the original view order."""

    def __init__(self, num_features, eps=1e-3, affine=True):
        super().__init__(num_features, eps=eps, momentum=0.01, affine=affine)

    def forward(self, x, tree, depth):
        if not self.training:
            raise RuntimeError("The oldest detector uses live BatchNorm. Call model.train().")
        return torch.cat(
            [nn.BatchNorm1d.forward(self, rows) for rows in x.split(tree.lengths[depth])], dim=0
        )


class ConvBnRelu(nn.Module):
    def __init__(
        self,
        channel_in,
        channel_out,
        kernel=3,
        stride=1,
        only_occupied=False,
        momentum=0.01,
        eps=0.001,
        max_buffer=int(8e8),
    ):
        super().__init__()
        self.conv = OctreeConv(channel_in, channel_out, kernel, stride, only_occupied, max_buffer)
        self.bn = PerOctreeNorm1d(channel_out, eps)
        self.bn.momentum = momentum
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, tree, depth):
        return self.relu(self.bn(self.conv(x, tree, depth), tree, depth))
