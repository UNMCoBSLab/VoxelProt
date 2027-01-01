"""Octree convolution layers shared by the training architectures.

The single-tree ResNet uses per-forward indexing plans. The general path
keeps the historical chunking and the random draw order of VGG dropout.
"""
import math
import torch
import torch.nn as nn
from torch.autograd import Function

from .inputsignal import pad_level
from .resnet_ops import ResNetInput



class OctreeConvFunction(Function):
    @staticmethod
    def forward(ctx, inputsignal, weights, octree, depth,
                in_channels, out_channels, kernel=3, stride=1,
                only_occupied=False, max_buffer=200_000_000):
        octree_conv = OctreeConv(
            in_channels, out_channels, kernel, stride,
            only_occupied, max_buffer
        )
        # The archived fallback initialized its temporary layer twice.
        # Preserve those RNG draws for legacy networks with dropout without
        # ever replacing the registered weights on the real layer.
        octree_conv.Initialize()
        octree_conv.setup(octree, depth)
        out = octree_conv.check_and_init(inputsignal)
        out = octree_conv.forward_gemm(out, inputsignal, weights)

        ctx.save_for_backward(inputsignal, weights)
        ctx.octree_conv = octree_conv
        return out

    @staticmethod
    def backward(ctx, grad):
        inputsignal, weights = ctx.saved_tensors
        octree_conv = ctx.octree_conv

        grad_out = None
        if ctx.needs_input_grad[0]:
            grad_out = torch.zeros_like(inputsignal)
            grad_out = octree_conv.backward_gemm(grad_out, grad, weights)

        grad_w = None
        if ctx.needs_input_grad[1]:
            grad_w = torch.zeros_like(weights)
            grad_w = octree_conv.weight_gemm(grad_w, inputsignal, grad)

        return (grad_out, grad_w) + (None,) * 8


octree_conv = OctreeConvFunction.apply


class OctreeConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel=3, stride=1,
                 only_occupied=False, max_buffer=200_000_000):
        super().__init__()
        if kernel not in (1, 3):
            raise ValueError(f"kernel must be 1 or 3, got {kernel}")
        if stride not in (1, 2):
            raise ValueError(f"stride must be 1 or 2, got {stride}")

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.kernel = kernel
        self.only_occupied = only_occupied
        self.max_buffer = max_buffer

        self.full_dim_filter = kernel ** 3
        self.weights_shape = (self.full_dim_filter, self.in_channels, self.out_channels)
        self.weights = nn.Parameter(torch.empty(*self.weights_shape))
        self.Initialize()

        self.filter_size = f"{kernel}*{kernel}*{kernel}"
        self.dim_filter = self.full_dim_filter

    def Initialize(self):
        std = math.sqrt(
            2.0 / float(
                (self.weights_shape[0] * self.weights_shape[1]) +
                (self.weights_shape[0] * self.weights_shape[2])
            )
        )
        bound = math.sqrt(3.0) * std
        with torch.no_grad():
            self.weights.uniform_(-bound, bound)

    def forward(self, inputSignal, octree, depth):
        if isinstance(octree, ResNetInput):
            fast = octree.convolve(self, inputSignal, depth)
            if fast is not None:
                return fast
        weights = self.weights
        D = octree_conv(
            inputSignal, weights, octree, depth,
            self.in_channels, self.out_channels,
            self.kernel, self.stride, self.only_occupied, self.max_buffer
        )
        if self.stride == 2 and not self.only_occupied:
            D = self.padding(D, octree, depth - 1)
        return D

    def setup(self, octree, depth):
        self.in_depth = depth
        self.out_depth = depth - 1 if self.stride == 2 else depth
        self.neigh_depth = depth

        if self.only_occupied:
            self.in_h = int(octree.nempty_num[self.in_depth])
            self.out_h = int(octree.nempty_num[self.out_depth])
        else:
            self.in_h = int(octree.num[self.in_depth])
            self.out_h = int(octree.num[self.out_depth])
            if self.stride == 2:
                self.out_h = int(octree.nempty_num[self.out_depth])

        self.in_shape = (self.in_h, self.in_channels)
        self.out_shape = (self.out_h, self.out_channels)

        raw_neigh = octree.get_neigh(self.neigh_depth, self.only_occupied)

        if self.kernel == 1:
            center = raw_neigh.shape[1] // 2
            self.neigh = raw_neigh[:, center:center + 1]
        else:
            self.neigh = raw_neigh

        self.dim_filter = int(self.neigh.shape[1])
        self.filter_size = f"{self.dim_filter}"

        self.buffer_n = 1
        self.buffer_h = int(self.neigh.shape[0])
        ideal_size = self.buffer_h * self.dim_filter * self.in_channels
        if ideal_size > self.max_buffer:
            self.buffer_n = (ideal_size + self.max_buffer - 1) // self.max_buffer
            self.buffer_h = (self.buffer_h + self.buffer_n - 1) // self.buffer_n
        self.buffer_shape = (self.buffer_h, self.dim_filter, self.in_channels)

    def check_and_init(self, inputsignal):
        check = tuple(inputsignal.shape) == self.in_shape
        torch._assert(check, f'Wrong input shape. Expected {self.in_shape}, got {tuple(inputsignal.shape)}')
        return inputsignal.new_zeros(self.out_shape)

    def _chunks(self):
        for i in range(self.buffer_n):
            start = i * self.buffer_h
            stop = min(start + self.buffer_h, self.neigh.shape[0])
            if start < stop:
                yield slice(start, stop), self.neigh[start:stop]

    def _columns(self, x):
        buffer = x.new_empty(self.buffer_shape)
        for rows, neighbors in self._chunks():
            chunk = buffer[:neighbors.shape[0]]
            chunk.zero_()
            valid = neighbors >= 0
            chunk[valid] = x[neighbors[valid]]
            yield rows, chunk.flatten(1, 2)

    def forward_gemm(self, out, inputsignal, weights):
        filters = weights.flatten(0, 1).float()
        for rows, columns in self._columns(inputsignal):
            out[rows] = torch.mm(columns.float(), filters)
        return out

    def backward_gemm(self, grad_out, grad, weights):
        for rows, neighbors in self._chunks():
            columns = torch.mm(grad[rows], weights.flatten(0, 1).t())
            columns = columns.view(-1, self.dim_filter, self.in_channels)
            valid = neighbors >= 0
            self.scatter_addition(columns[valid], neighbors[valid], out=grad_out, dim=0)
        return grad_out

    def weight_gemm(self, grad_w, inputsignal, grad):
        flat = grad_w.flatten(0, 1)
        for rows, columns in self._columns(inputsignal):
            flat.addmm_(columns.t(), grad[rows])
        return grad_w

    def padding(self, inputsignal, octree, depth, pading_val=0.0):
        return pad_level(inputsignal, octree, depth, pading_val)

    def scatter_addition(self, src, index, out, dim=-1):
        d, s, ind = dim, src, index

        if d < 0:
            d = s.dim() + d
        if ind.dim() == 1:
            for _ in range(0, d):
                ind = ind.unsqueeze(0)
        for _ in range(ind.dim(), s.dim()):
            ind = ind.unsqueeze(-1)

        index = ind.expand_as(s)
        return out.scatter_add_(dim, index, src)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"kernel_size={self.filter_size}, "
            f"stride={self.stride}, "
            f"only_occupied={self.only_occupied}"
        )


class ConvBnRelu(nn.Module):
    """Original convolution, running-statistics BatchNorm and ReLU."""

    def __init__(self, channel_in, channel_out, kernel=3, stride=1, only_occupied=False,
                 momentum=0.01, eps=0.001, max_buffer=200_000_000):
        super().__init__()
        self.conv = OctreeConv(channel_in, channel_out, kernel=kernel, stride=stride,
                               only_occupied=only_occupied, max_buffer=max_buffer)
        self.bn = nn.BatchNorm1d(channel_out, eps=eps, momentum=momentum)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, inputSignal, octree, depth):
        return self.relu(self.bn(self.conv(inputSignal, octree, depth)))
