"""Merge prebuilt neighborhoods with separate node and occupied-node offsets."""

import torch

from .octree import Octree


def merge_octrees(octrees, build_neigh=True):
    if not octrees or not build_neigh:
        raise ValueError("Supply complete detection trees with neighborhoods.")
    first = octrees[0]
    depth = first.depth
    device = first.features[depth].device
    if any(
        t.depth != depth
        or t.full_depth != first.full_depth
        or t.batch_size != 1
        or t.features[depth].device != device
        for t in octrees
    ):
        raise ValueError("Every rotation must be a single tree with the same device and depths.")
    forest = Octree(device, depth, first.full_depth, len(octrees))
    forest.lengths = {}
    forest.stencils = {}
    forest.identity_center = {}
    forest.num = torch.stack([t.num for t in octrees]).sum(0)
    forest.nempty_num = torch.stack([t.nempty_num for t in octrees]).sum(0)
    # Build each view's neighborhoods before the merge. Never search across trees.
    for d in range(depth + 1):
        lengths = tuple(len(t.shuffle_keys[d]) for t in octrees)
        forest.lengths[d] = lengths
        keys, labels, neighs = [], [], []
        full_offset = occ_offset = 0
        for i, t in enumerate(octrees):
            keys.append((t.shuffle_keys[d] & ((1 << 48) - 1)) | (i << 48))
            a = t.label[d]
            # A nonnegative label indexes the occupied rows. Their count is available
            # from the next layer's padded width or from the final feature matrix.
            labels.append(torch.where(a >= 0, a + occ_offset, a) if i else a)
            if d:
                ns = t.neighs[d]
                if ns is None:
                    raise ValueError("A view has no neighborhood table.")
                neighs.append(torch.where(ns >= 0, ns + full_offset, ns) if i else ns)
            full_offset += lengths[i]
            occ_offset += len(t.features[d]) if d == depth else len(t.shuffle_keys[d + 1]) // 8
        forest.shuffle_keys[d] = torch.cat(keys)
        forest.label[d] = torch.cat(labels)
        if d:
            forest.neighs[d] = torch.cat(neighs)
    for attr in ("features", "normals", "points"):
        getattr(forest, attr)[depth] = torch.cat([getattr(t, attr)[depth] for t in octrees])
    return forest
