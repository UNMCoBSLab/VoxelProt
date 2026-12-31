"""Sample the APBS grid without allocating a dictionary of the entire volume."""

import numpy as np
import torch


def build_dictionary(g):
    """Compatibility function for callers that explicitly request the whole grid.
    Args:
        g(gridData.core.Grid): the gridData from APBS.
    Returns:
        dictionary: k is the coordinates and value is the corresponding value
    """
    # elec_corrs store all coordinates of grid
    elec_corrs = {}
    for x in range(np.shape(g.grid)[0]):
        for y in range(np.shape(g.grid)[1]):
            for z in range(np.shape(g.grid)[2]):
                if g.grid[x, y, z] >= 30:
                    elec_corrs[(x, y, z)] = float(30)
                elif g.grid[x, y, z] <= -30:
                    elec_corrs[(x, y, z)] = float(-30)
                else:
                    elec_corrs[(x, y, z)] = float(g.grid[x, y, z])
    return elec_corrs


def map_to_range(arr, min_v, max_v):
    # np.interp treats a constant input as the upper endpoint, as in the source.
    return np.interp(arr, (arr.min(), arr.max()), (min_v, max_v))


def _cell_index(coords, origin, step):
    # The uploaded loop calls .item() before subtraction and floor division.
    # Match the scalar promotion rules, including float32 grid spacing.
    diff = 0.0 - origin
    a = np.asarray(coords, dtype=np.asarray(diff).dtype) - origin
    with np.errstate(divide="ignore", invalid="ignore"):
        dtype = np.asarray(diff // step).dtype
        return np.floor_divide(a.astype(dtype, copy=False), step)


def getPoiBol(g, surfacePoints):
    """Sample cells with the same boundary, precision and normalization rules."""
    points = (
        surfacePoints.detach().cpu().numpy()
        if isinstance(surfacePoints, torch.Tensor)
        else np.asarray(surfacePoints)
    )
    grid = np.asarray(g.grid)
    indices = [_cell_index(points[:, i], g.origin[i], g.delta[i]) for i in range(3)]
    valid = np.ones(len(points), dtype=bool)
    for index, bound in zip(indices, grid.shape):
        valid &= (index >= 0) & (index < bound)
    cells = tuple(index[valid].astype(np.intp) for index in indices)
    values = torch.zeros((len(points), 1))
    sampled = np.asarray(grid[cells], dtype=np.float64)
    values.numpy()[valid, 0] = np.clip(sampled, -30.0, 30.0)
    return torch.from_numpy(map_to_range(values.numpy(), -1, 1))
