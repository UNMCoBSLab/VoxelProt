"""Single-octree VoxelProt ResNet. Module names and order match ResNet_5_0.pth."""
import torch
from torch import nn

from .convolutionallayer import ConvBnRelu, OctreeConv
from .globalAvgPool import GlobalAvgPool
from .inputsignal import InputSignal
from .maxpooling import MaxPool
from .resnet_ops import ResNetInput


class ProjectionResBlock(nn.Module):
    """Bottleneck with a learned skip connection to the wider channel space."""

    def __init__(self, channel_in, channel_out, stride=1, only_occupied=False,
                 momentum=0.01, eps=0.001, max_buffer=200_000_000):
        super().__init__()
        self.expansion = 4
        self.channel_in, self.channel_out = channel_in, channel_out
        self.intermediate_channels = mid = channel_out // self.expansion
        self.stride, self.only_occupied = stride, only_occupied
        self.momentum, self.eps, self.max_buffer = momentum, eps, max_buffer
        conv = dict(stride=stride, only_occupied=only_occupied, max_buffer=max_buffer)
        block = dict(conv, momentum=momentum, eps=eps)
        self.conv_bn_relu1 = ConvBnRelu(channel_in, mid, kernel=1, **block)
        self.conv_bn_relu2 = ConvBnRelu(mid, mid, kernel=3, **block)
        self.conv3 = OctreeConv(mid, channel_out, kernel=1, **conv)
        self.bn3 = nn.BatchNorm1d(channel_out, eps=eps, momentum=momentum)
        self.conv_projection = OctreeConv(channel_in, channel_out, kernel=1, **conv)
        self.bn_projection = nn.BatchNorm1d(channel_out, eps=eps, momentum=momentum)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, octree, depth):
        projection = x.clone()
        x = self.conv_bn_relu1(x, octree, depth)
        x = self.conv_bn_relu2(x, octree, depth)
        x = self.bn3(self.conv3(x, octree, depth))
        p = self.bn_projection(self.conv_projection(projection, octree, depth))
        return self.relu(x + p)


class IdentityResBlock(nn.Module):
    """Bottleneck with an identity skip connection."""

    def __init__(self, channel_in, stride=1, only_occupied=False,
                 momentum=0.01, eps=0.001, max_buffer=200_000_000):
        super().__init__()
        self.expansion = 4
        self.channel_in = channel_in
        self.intermediate_channels = mid = channel_in // self.expansion
        self.stride, self.only_occupied = stride, only_occupied
        self.momentum, self.eps, self.max_buffer = momentum, eps, max_buffer
        conv = dict(stride=stride, only_occupied=only_occupied, max_buffer=max_buffer)
        block = dict(conv, momentum=momentum, eps=eps)
        self.conv_bn_relu1 = ConvBnRelu(channel_in, mid, kernel=1, **block)
        self.conv_bn_relu2 = ConvBnRelu(mid, mid, kernel=3, **block)
        self.conv3 = OctreeConv(mid, channel_in, kernel=1, **conv)
        self.bn = nn.BatchNorm1d(channel_in, eps=eps, momentum=momentum)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x, octree, depth):
        identity = x.clone()
        x = self.conv_bn_relu1(x, octree, depth)
        x = self.conv_bn_relu2(x, octree, depth)
        x = self.bn(self.conv3(x, octree, depth))
        x += identity
        return self.relu(x)


class ResNet(nn.Module):
    """16 input channels, 128 then 256 hidden channels, and two output logits.

    The original checkpoint uses BatchNorm1d with running statistics. Keep
    the historic attribute names and registration order for full Adam resume.
    """

    def __init__(self, channel_in=16, num_classes=2, kernel=3, depth=4,
                 stride=1, only_occupied=False, momentum=0.01, eps=0.001,
                 max_buffer=200_000_000):
        super().__init__()
        self.kernel, self.depth = kernel, depth
        self.channel_in, self.num_classes = channel_in, num_classes
        self.channel_out = [2 ** max(11 - i, 3) for i in range(depth, 2, -1)]
        self.stride, self.only_occupied = stride, only_occupied
        self.momentum, self.eps, self.max_buffer = momentum, eps, max_buffer
        first, second = self.channel_out[:2]
        self.input_signal = InputSignal(only_occupied)
        self.conv_bn_relu1 = ConvBnRelu(
            channel_in, first, kernel=1, stride=stride, only_occupied=only_occupied,
            momentum=momentum, eps=eps, max_buffer=max_buffer,
        )
        # The training code uses the original block defaults in both stages.
        self.iRB1 = IdentityResBlock(first)
        self.iRB2 = IdentityResBlock(first)
        self.iRB3 = IdentityResBlock(first)
        self.mp = MaxPool()
        self.pRB1 = ProjectionResBlock(first, second)
        self.iRB5 = IdentityResBlock(second)
        self.iRB6 = IdentityResBlock(second)
        self.ave_mp = GlobalAvgPool()
        self.fcs = nn.Linear(self.channel_out[-1], num_classes)

    def forward(self, octree, batch_size=1):
        if batch_size != 1 or getattr(octree, "batch_size", 1) != 1:
            raise ValueError("Pass one tree per forward pass to this ResNet.")
        tree = ResNetInput(octree)
        depth = tree.depth
        x = self.input_signal(tree).to(torch.float)
        x = self.conv_bn_relu1(x, tree, depth)
        x = self.iRB1(x, tree, depth)
        x = self.iRB2(x, tree, depth)
        x = self.iRB3(x, tree, depth)
        x = self.mp(x, tree, depth)
        x = self.pRB1(x, tree, depth - 1)
        x = self.iRB5(x, tree, depth - 1)
        x = self.iRB6(x, tree, depth - 1)
        return self.fcs(self.ave_mp(x, tree, depth - 1))
