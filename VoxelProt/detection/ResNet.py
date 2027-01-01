"""Batched detection ResNet with one independent normalization per tree."""

import torch
import torch.nn as nn

from .convolutionallayer import ConvBnRelu, OctreeConv, PerOctreeNorm1d
from .globalAvgPool import GlobalAvgPool
from .inputsignal import InputSignal
from .maxpooling import MaxPool


class ProjectionResBlock(nn.Module):
    def __init__(
        self,
        channel_in,
        channel_out,
        stride=1,
        only_occupied=False,
        momentum=0.01,
        eps=0.001,
        max_buffer=int(8e8),
    ):
        super().__init__()
        self.expansion = 4
        self.channel_in = channel_in
        self.channel_out = channel_out
        self.intermediate_channels = int(self.channel_out / self.expansion)
        self.stride = stride
        self.only_occupied = only_occupied
        self.momentum = momentum
        self.eps = eps
        self.max_buffer = max_buffer

        self.conv_bn_relu1 = ConvBnRelu(
            self.channel_in,
            self.intermediate_channels,
            kernel=1,
            stride=self.stride,
            only_occupied=self.only_occupied,
            momentum=self.momentum,
            eps=self.eps,
            max_buffer=self.max_buffer,
        )

        self.conv_bn_relu2 = ConvBnRelu(
            self.intermediate_channels,
            self.intermediate_channels,
            kernel=3,
            stride=self.stride,
            only_occupied=self.only_occupied,
            momentum=self.momentum,
            eps=self.eps,
            max_buffer=self.max_buffer,
        )

        self.conv3 = OctreeConv(
            self.intermediate_channels,
            self.channel_out,
            kernel=1,
            stride=self.stride,
            only_occupied=self.only_occupied,
            max_buffer=self.max_buffer,
        )
        self.bn3 = PerOctreeNorm1d(self.channel_out, eps=self.eps, affine=True)

        self.conv_projection = OctreeConv(
            self.channel_in,
            self.channel_out,
            kernel=1,
            stride=self.stride,
            only_occupied=self.only_occupied,
            max_buffer=self.max_buffer,
        )
        self.bn_projection = PerOctreeNorm1d(self.channel_out, eps=self.eps, affine=True)

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, octree, depth):
        projection = x

        x = self.conv_bn_relu1(x, octree, depth)
        x = self.conv_bn_relu2(x, octree, depth)

        x = self.conv3(x, octree, depth)
        x = self.bn3(x, octree, depth)

        p = self.conv_projection(projection, octree, depth)
        p = self.bn_projection(p, octree, depth)

        x = x + p
        x = self.relu(x)
        return x


class IdentityResBlock(nn.Module):
    def __init__(
        self,
        channel_in,
        stride=1,
        only_occupied=False,
        momentum=0.01,
        eps=0.001,
        max_buffer=int(8e8),
    ):
        super().__init__()
        self.expansion = 4
        self.channel_in = channel_in
        self.intermediate_channels = int(self.channel_in / self.expansion)
        self.stride = stride
        self.only_occupied = only_occupied
        self.momentum = momentum
        self.eps = eps
        self.max_buffer = max_buffer

        self.conv_bn_relu1 = ConvBnRelu(
            self.channel_in,
            self.intermediate_channels,
            kernel=1,
            stride=self.stride,
            only_occupied=self.only_occupied,
            momentum=self.momentum,
            eps=self.eps,
            max_buffer=self.max_buffer,
        )

        self.conv_bn_relu2 = ConvBnRelu(
            self.intermediate_channels,
            self.intermediate_channels,
            kernel=3,
            stride=self.stride,
            only_occupied=self.only_occupied,
            momentum=self.momentum,
            eps=self.eps,
            max_buffer=self.max_buffer,
        )

        self.conv3 = OctreeConv(
            self.intermediate_channels,
            self.channel_in,
            kernel=1,
            stride=self.stride,
            only_occupied=self.only_occupied,
            max_buffer=self.max_buffer,
        )
        self.bn = PerOctreeNorm1d(self.channel_in, eps=self.eps, affine=True)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, octree, depth):
        identity = x

        x = self.conv_bn_relu1(x, octree, depth)
        x = self.conv_bn_relu2(x, octree, depth)

        x = self.conv3(x, octree, depth)
        x = self.bn(x, octree, depth)

        x += identity
        x = self.relu(x)
        return x


class ResNet(nn.Module):
    def __init__(
        self,
        channel_in=16,
        num_classes=2,
        kernel=3,
        depth=4,
        stride=1,
        only_occupied=False,
        momentum=0.01,
        eps=0.001,
        max_buffer=int(8e8),
    ):
        super().__init__()
        self.kernel = kernel
        self.depth = depth
        self.channel_in = channel_in
        self.num_classes = num_classes
        self.channel_out = [2 ** (max(11 - i, 3)) for i in range(self.depth, 2, -1)]
        self.stride = stride
        self.only_occupied = only_occupied
        self.momentum = momentum
        self.eps = eps
        self.max_buffer = max_buffer

        self.input_signal = InputSignal(self.only_occupied)

        self.conv_bn_relu1 = ConvBnRelu(
            channel_in,
            self.channel_out[0],
            kernel=1,
            stride=self.stride,
            only_occupied=self.only_occupied,
            momentum=self.momentum,
            eps=self.eps,
            max_buffer=self.max_buffer,
        )

        self.iRB1 = IdentityResBlock(
            self.channel_out[0],
            stride=1,
            only_occupied=False,
            momentum=0.01,
            eps=0.001,
            max_buffer=int(8e8),
        )
        self.iRB2 = IdentityResBlock(
            self.channel_out[0],
            stride=1,
            only_occupied=False,
            momentum=0.01,
            eps=0.001,
            max_buffer=int(8e8),
        )
        self.iRB3 = IdentityResBlock(
            self.channel_out[0],
            stride=1,
            only_occupied=False,
            momentum=0.01,
            eps=0.001,
            max_buffer=int(8e8),
        )
        self.mp = MaxPool()

        self.pRB1 = ProjectionResBlock(
            self.channel_out[0],
            self.channel_out[1],
            stride=1,
            only_occupied=False,
            momentum=0.01,
            eps=0.001,
            max_buffer=int(8e8),
        )
        self.iRB5 = IdentityResBlock(
            self.channel_out[1],
            stride=1,
            only_occupied=False,
            momentum=0.01,
            eps=0.001,
            max_buffer=int(8e8),
        )
        self.iRB6 = IdentityResBlock(
            self.channel_out[1],
            stride=1,
            only_occupied=False,
            momentum=0.01,
            eps=0.001,
            max_buffer=int(8e8),
        )

        self.ave_mp = GlobalAvgPool()
        self.fcs = nn.Linear(self.channel_out[-1], self.num_classes)

    def forward(self, octree):
        x = self.input_signal(octree).to(torch.float)

        x = self.conv_bn_relu1(x, octree, octree.depth)

        x = self.iRB1(x, octree, octree.depth)
        x = self.iRB2(x, octree, octree.depth)
        x = self.iRB3(x, octree, octree.depth)
        x = self.mp(x, octree, octree.depth)

        x = self.pRB1(x, octree, octree.depth - 1)
        x = self.iRB5(x, octree, octree.depth - 1)
        x = self.iRB6(x, octree, octree.depth - 1)

        x = self.ave_mp(x, octree, depth=octree.depth - 1)
        # Keep the 1 x C final matrix shape for every view, as in the source.
        return torch.cat([self.fcs(row) for row in x.split(1)], dim=0)
