import torch
import torch.nn.functional as F

from VoxelProt.surface2Octree.shufflekeytable import shufflekey2xyz, xyz2shufflekey


class Octree:
    """Builds an octree from an input point cloud( in range [-1,1]).
    Args:
      depth (int): The octree depth. default to 4.
      full_depth (int): The octree layers which are shorter than full_depth are forced to be full.default to 2
      batch_size (int): The octree batch size. default to 1
      device (str): `cpu` or `gpu`. default: `gpu`
    """

    def __init__(self, device, depth=4, full_depth=2, batch_size=1):
        self.depth = depth
        self.full_depth = full_depth
        self.batch_size = batch_size
        self.device = device
        # Initialize the Octree status and construct several lookup tables
        self.initialize()

    def initialize(self):
        """Initialize the Octree status and constructs several lookup tables."""

        # shuffle keys and labels of each octant in each octree layer
        self.shuffle_keys = [None] * (self.depth + 1)
        self.label = [None] * (self.depth + 1)

        # neighs is to store the suffle key of each octant
        self.neighs = [None] * (self.depth + 1)

        # to store the features, normals and coordinates of each octant
        self.features = [None] * (self.depth + 1)
        self.normals = [None] * (self.depth + 1)
        self.points = [None] * (self.depth + 1)

        # put these on device
        self.num = torch.zeros((self.depth + 1), dtype=torch.int32, device=self.device)
        self.nempty_num = torch.zeros((self.depth + 1), dtype=torch.int32, device=self.device)

        # small reusable tensors / tables
        self._disp27 = self.meshgrid(min=-1, max=1)
        self._arange8 = torch.arange(8, device=self.device)

        # cache for full-layer neighborhood templates
        self._full_neigh_cache = {}

        self.parent_table, self.child_table = self.search_neigh_table()

    def _get_full_neigh_template(self, depth):
        key = (depth, self.batch_size, str(self.device))
        if key in self._full_neigh_cache:
            return self._full_neigh_cache[key]

        n = 1 << (3 * depth)
        shufflekey = torch.arange(n, dtype=torch.long, device=self.device)
        x, y, z, _ = shufflekey2xyz(shufflekey, depth)

        xyz = torch.stack([x, y, z], dim=-1)  # (N, 3)
        xyz = xyz.unsqueeze(1) + self._disp27  # (N, 27, 3)
        xyz = xyz.view(-1, 3)  # (N*27, 3)

        neigh = xyz2shufflekey(xyz[:, 0], xyz[:, 1], xyz[:, 2], depth=depth)

        batch_ids = torch.arange(self.batch_size, dtype=torch.int32, device=self.device)
        neigh = neigh + batch_ids.unsqueeze(1) * n

        empty_neigh = torch.logical_or((xyz < 0).any(1), (xyz >= (1 << depth)).any(1))
        neigh[:, empty_neigh] = -1

        neigh = neigh.view(-1, 27)
        self._full_neigh_cache[key] = neigh
        return neigh

    def build_neigh(self):
        """In the depth-th layer, let each octant as the core, then create a 3x3x3 neighbors for each core.
        If one neigh is missing ,set it to -1
        otherwise, octants are sorted by their shuffle key and get a index value. And the neighbor are represented by this index vaue
        output: implement the self.neighs
        """
        for depth in range(1, self.depth + 1):
            if depth <= self.full_depth:
                self.neighs[depth] = self._get_full_neigh_template(depth)

            else:
                child_p = self.label[depth - 1]
                mask = child_p >= 0
                neigh_p = self.neighs[depth - 1][mask]  # (N, 27)
                neigh_p = neigh_p[:, self.parent_table]  # (N, 8, 27)
                child_p = child_p[neigh_p]  # (N, 8, 27)
                # Preserve the original boundary convention used for training.
                invalid = child_p < 0  # (N, 8, 27)
                neigh = child_p * 8 + self.child_table
                neigh[invalid] = -1
                self.neighs[depth] = neigh.view(-1, 27)

    def build_octree(self, point_cloud):
        """Builds an octree from a point cloud.
        Args:
          point_cloud (Points): The input point cloud. in range [-1,1]
        """
        self.device = point_cloud.device

        # normalize points from [-1, 1] to [0, 2^depth]
        points = (point_cloud.points + 1.0) * (2 ** (self.depth - 1))

        # layer 0 to full_layer: the octree is full in these layers
        for d in range(self.full_depth + 1):
            n = 1 << (3 * d)
            self.shuffle_keys[d] = torch.arange(n, dtype=torch.long, device=self.device)
            self.label[d] = torch.arange(n, dtype=torch.int32, device=self.device)
            self.num[d] = n
            self.nempty_num[d] = n

        # for each surface point, get its shuffle key value in the finest level
        # and sort it
        sk = xyz2shufflekey(points[:, 0], points[:, 1], points[:, 2], depth=self.depth)
        keys, idx, counts = torch.unique(
            sk.to(self.device), return_inverse=True, return_counts=True
        )

        # layer depth_ to full_layer_
        for d in range(self.depth, self.full_depth, -1):
            # compute parent key
            parent_key = keys >> 3
            parent_key, parent_idx = torch.unique_consecutive(parent_key, return_inverse=True)

            # get the children key based on the parent key
            # key = (parent_key.unsqueeze(-1) * 8).to(self.device) + torch.arange(8, device=self.device)
            key = parent_key.unsqueeze(-1) * 8 + self._arange8
            self.shuffle_keys[d] = key.view(-1)
            self.num[d] = key.numel()
            self.nempty_num[d] = keys.numel()

            # update the label
            addr = (parent_idx << 3) | (keys % 8)
            l = -torch.ones(key.numel(), dtype=torch.int32, device=self.device)
            l[addr] = torch.arange(keys.numel(), dtype=torch.int32, device=self.device)
            self.label[d] = l

            # update the shuffle key for the next iteration
            keys = parent_key

        # create the label for the layer full_layer(d=2),
        L = -torch.ones_like(self.label[self.full_depth])
        L[keys] = torch.arange(keys.numel(), dtype=torch.int32, device=self.device)
        self.label[self.full_depth] = L
        self.nempty_num[self.full_depth] = keys.numel()

        # average the input signal for the last octree layer(d=4)
        # points, features are the average value of all points in each octant
        # normal vector are the normalized average value of all points in each octant
        points = self.scatter_addition(points, idx, dim=0)
        countsf = counts.unsqueeze(1).to(points.device)

        self.points[self.depth] = points / countsf

        normals = self.scatter_addition(point_cloud.normals, idx, dim=0)
        self.normals[self.depth] = F.normalize(normals)

        features = self.scatter_addition(point_cloud.features, idx, dim=0)
        self.features[self.depth] = features / countsf
        return

    def get_input_signal(self):
        """Get the input feature signals in the finest level.
        Output is a N*M (tensor): N is each occupied octant. M is the normals and chemical features
        [normal_x, normal_y, normal_z, hydropathy, electrostatics, hydrogenpotential]
        """
        # normals
        features = []
        features.append(self.normals[self.depth])

        # chemical featuers
        features.append(self.features[self.depth])
        return torch.cat(features, dim=1)

    def get_neigh(self, depth, occupied=False):
        """Returns the neighborhoods given the depth at a filter 3*3*3.
        Args:
          depth (int): >0
          occupied (bool): If True, only returns the neighborhoods of the occupied octants.
        """
        neigh = self.neighs[depth]
        if occupied:
            l = self.label[depth]
            occupied_octant = l >= 0
            neigh = neigh[occupied_octant]
            valid = neigh >= 0
            neigh[valid] = l[neigh[valid]].long()  # remap the index

        return neigh

    ## here are four helpers
    def rng_grid(self, min, max):
        r"""Builds a mesh grid in :obj:`[min, max]` (:attr:`max` included)."""

        rng = torch.arange(min, max + 1, dtype=torch.long, device=self.device)
        grid = torch.meshgrid(rng, rng, rng, indexing="ij")
        grid = torch.stack(grid, dim=-1).view(-1, 3)  # (27, 3)
        return grid

    def search_neigh_table(self):
        """construct the look up tables for neighborhood searching"""
        center = self.rng_grid(2, 3)  # (8, 3)
        displacement = self.rng_grid(-1, 1)  # (27, 3)
        neigh = center.unsqueeze(1) + displacement  # (8, 27, 3)
        parent = torch.div(neigh, 2, rounding_mode="trunc")
        child = neigh % 2
        return torch.sum(parent * torch.tensor([9, 3, 1]).to(self.device), dim=2).to(
            self.device
        ), torch.sum(child * torch.tensor([4, 2, 1]).to(self.device), dim=2).to(self.device)

    def scatter_addition(self, src, index, dim=0):
        if dim != 0:
            raise NotImplementedError("Fast scatter_addition only supports dim=0")

        src = src.to(self.device)
        # make sure index is on the same device as src/out
        index = index.to(device=src.device, dtype=torch.long)

        if index.numel() == 0:
            shape = list(src.shape)
            shape[0] = 0
            return src.new_zeros(shape)

        out_size = int(index.max().item()) + 1
        out_shape = (out_size,) + tuple(src.shape[1:])
        out = src.new_zeros(out_shape)

        index_expanded = index.view(-1, *([1] * (src.dim() - 1))).expand_as(src)
        out.scatter_add_(0, index_expanded, src)
        return out

    def cumsum(self, data, dim=1, exclusive=False):
        """Extends :func:`torch.cumsum`
        Args:
          data (torch.Tensor): The input data.
          dim (int): The dimension to do the operation over.default to 1.
          exclusive (bool): If false, the behavior is the same as torch.cumsum.
              if true, returns the cumulative sum exclusively. Note that if ture,
              the shape of output tensor is larger by 1 than data in the
              dimension where the computation occurs.
        """

        out = torch.cumsum(data, dim)

        if exclusive:
            size = list(data.size())
            size[dim] = 1
            zeros = data.new_zeros(size)
            out = torch.cat([zeros, out], dim)
        return out

    def meshgrid(self, min, max):
        """create a mesh grid in [min, max]"""
        rng = torch.arange(min, max + 1, dtype=torch.long, device=self.device)
        grid = torch.meshgrid(rng, rng, rng, indexing="ij")
        grid = torch.stack(grid, dim=-1).view(-1, 3)
        return grid
