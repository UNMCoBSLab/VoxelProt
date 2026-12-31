"""Sample the VoxelProt surface using the reference random stream and precision."""

import numpy as np
import torch
import torch.nn.functional as F
from pykeops.torch import LazyTensor

if __package__:
    from .curvatures import curvatures
    from .dictionary import distVDW
else:
    from curvatures import curvatures
    from dictionary import distVDW


def cal_atomtype_radius(protein_atoms):
    """Return the original van der Waals class index for every atom."""
    atom_type = [0] * len(protein_atoms)
    for i, atom in enumerate(protein_atoms):
        s3 = str(atom)[6:9]
        s2, s1 = s3[:2], s3[:1]
        if s3 == "IOD":
            atom_type[i] = 8
        elif s2 == "NA":
            atom_type[i] = 9
        elif s2 == "MG":
            atom_type[i] = 11
        elif s2 == "ZN":
            atom_type[i] = 12
        elif s2 == "CA":
            atom_type[i] = 13
        elif s2 == "FE":
            atom_type[i] = 14
        elif s2 == "CL":
            atom_type[i] = 7
        elif s2 == "SE":
            atom_type[i] = 5
        elif s1 == "K":
            atom_type[i] = 10
        elif s1 == "H":
            atom_type[i] = 1
        elif s1 == "C":
            atom_type[i] = 0
        elif s1 == "N":
            atom_type[i] = 3
        elif s1 == "O":
            atom_type[i] = 2
        elif s1 == "S":
            atom_type[i] = 4
        elif s1 == "P":
            atom_type[i] = 6
        else:
            atom_type[i] = 15

    return atom_type


def sample(atoms, distance=0.5, sup_sampling=40):
    """Draw the same default-dtype noise as the source before casting to the atoms."""
    if atoms.shape[0] == 0:
        return None
    num, dim = atoms.shape
    noise = torch.randn(num, sup_sampling, dim).type_as(atoms)
    return (atoms[:, None, :] + 10 * distance * noise).view(-1, dim)


def normalVector(points, atoms, smoothness=0.01):
    """Computes a normal vector for each surface point, which points out always.

    Args:
        points: (N,3) surfacePoints.
        atoms: (M,3) protein atoms.
    Returns:
        Tensor: (N,3) normal vector for each surface point
    """
    p = points.detach()
    p.requires_grad = True
    dists = soft_distances(atoms, p, smoothness=smoothness)
    Loss = (1.0 * dists).sum()
    g = torch.autograd.grad(Loss, p)[0]
    return F.normalize(g, p=2, dim=-1)


def soft_distances(x, y, smoothness=0.01):
    """Computes a soft distance function to the atom centers of a protein.

    Args:
        x (Tensor): (N,3) atom centers.
        y (Tensor): (M,3) sampling locations.
        smoothness (float, optional): atom radii.Defaults to .01.
    Returns:
        Tensor: (M,) values of the soft distance function on the points `y`.
    """
    # Build the (N, M, 1) symbolic matrix of squared distances:
    # (N, 1, 3) atoms
    x_i = LazyTensor(x[:, None, :])
    # (1, M, 3) sampling points
    y_j = LazyTensor(y[None, :, :])
    # (N, M, 1) squared distances
    D_ij = ((x_i - y_j) ** 2).sum(-1)

    return -smoothness * ((-D_ij.sqrt() / smoothness).logsumexp(dim=0)).view(-1)


@torch.enable_grad()
def gradDescent(protein_atoms_coor, samples, distance, smoothness=0.01, n_iter=4):
    samples = samples.detach().requires_grad_(True)
    for _ in range(n_iter):
        dists = soft_distances(protein_atoms_coor, samples, smoothness)
        loss = ((dists - distance) ** 2).sum()
        g = torch.autograd.grad(loss, samples)[0]
        with torch.no_grad():
            samples -= 0.5 * g
    return samples.detach()


@torch.enable_grad()
def removingOutliers(
    protein_atoms_coor, samples, distance, n_iter=4, smoothness=0.01, variance=0.001
):
    """Apply the source margin and exterior tests in the same order."""
    with torch.no_grad():
        dists = soft_distances(protein_atoms_coor, samples, smoothness=smoothness)
        mask = (dists - distance).abs() < variance * distance
    zz = samples.detach()
    for _ in range(n_iter):
        zz.requires_grad_(True)
        dists = soft_distances(protein_atoms_coor, zz, smoothness=smoothness)
        g = torch.autograd.grad((1.0 * dists).sum(), zz)[0]
        normals = F.normalize(g, p=2, dim=-1)
        with torch.no_grad():
            zz = zz + 1.0 * distance * normals
    with torch.no_grad():
        dists = soft_distances(protein_atoms_coor, zz, smoothness=smoothness)
        mask = mask & (dists > 1.5 * distance)
        return samples[mask].contiguous().detach()


@torch.enable_grad()
def createSurface(
    atomscoor,
    atomtypes_protein,
    batch=None,
    sup_sampling=5,
    smoothness=0.01,
    variance=0.001,
    n_iter=4,
    probe=1.4,
    scales=(1.5,),
    threshold=-0.7,
    reg=0.01,
    device="cuda",
):
    """Keep the reference float64 atom groups and float32 probe surface."""
    # The original np.empty((0, 3)) adds float64 precision before sampling.
    coords = np.asarray(atomscoor, dtype=np.float64)
    types = np.asarray(atomtypes_protein)
    groups = []
    for index in range(16):
        group = coords[types == index]
        if len(group) == 0:
            continue
        atoms = torch.from_numpy(group).to(device=device).contiguous()
        points = sample(atoms).detach().contiguous()
        distance = distVDW[index] - 1
        points = gradDescent(atoms, points, distance, smoothness=smoothness, n_iter=n_iter)
        points = removingOutliers(
            atoms, points, distance, n_iter=n_iter, smoothness=smoothness, variance=variance
        )
        groups.append(points)
    if not groups:
        raise ValueError("No atoms available to generate the surface.")
    atoms_SAS = torch.cat(groups, dim=0).to(torch.float32).detach().contiguous()
    if not len(atoms_SAS):
        raise ValueError("No van der Waals surface points remain after filtering.")
    samples_SAS = sample(atoms_SAS, sup_sampling=sup_sampling).detach().contiguous()
    samples_SAS = gradDescent(atoms_SAS, samples_SAS, probe, smoothness=smoothness, n_iter=n_iter)
    remainPoints = removingOutliers(
        atoms_SAS, samples_SAS, probe, n_iter=n_iter, smoothness=smoothness, variance=variance
    )
    if not len(remainPoints):
        raise ValueError("No surface points remain after the probe step.")
    nor_vector = normalVector(remainPoints, atoms_SAS, smoothness=smoothness)
    shape_index = curvatures(remainPoints, scales=scales, batch=batch, normals=nor_vector, reg=reg)
    shape_index3 = curvatures(remainPoints, scales=[3.0], batch=batch, normals=nor_vector, reg=reg)
    # Retain a one-dimensional array for zero, one, or many candidates.
    candidate_index = (shape_index < threshold).nonzero().reshape(-1)
    oriented_nor_vector = nor_vector * shape_index.view(-1, 1)
    return remainPoints, candidate_index, shape_index, oriented_nor_vector, shape_index3
