"""Kyte-Doolittle scores using the reference two-stage precision conversion."""

import numpy as np
import torch

if __package__:
    from .atomtype import nearest_atom_indices
    from .dictionary import Kyte_Doolittle
else:
    from atomtype import nearest_atom_indices
    from dictionary import Kyte_Doolittle


def scale_kd(protein_atoms_res):
    """Scale the double-precision lookup values before rounding the features."""
    values = np.array([float(Kyte_Doolittle[name]) for name in protein_atoms_res])
    return torch.from_numpy(2 * (values + 4.5) / 9 - 1).view(-1, 1)


def getKD(protein_atoms_coor, protein_atoms_res, surfacePoints, *, nearest=None):
    """Return a column in the dtype of the original torch.zeros allocation."""
    if nearest is None:
        nearest = nearest_atom_indices(protein_atoms_coor, surfacePoints)
    lookup = scale_kd(protein_atoms_res).to(dtype=torch.get_default_dtype())
    return lookup[torch.as_tensor(nearest, dtype=torch.long)]
