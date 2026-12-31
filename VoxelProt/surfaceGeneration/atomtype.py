"""Reference atom labels and a shared nearest-neighbor lookup."""

import numpy as np
import torch
from sklearn.neighbors import KDTree


def nearest_atom_indices(atom_xyz, surface_xyz):
    """Preserve the reference KDTree metric, precision, order and tie handling."""
    if isinstance(atom_xyz, torch.Tensor):
        atom_xyz = atom_xyz.detach().cpu().numpy()
    if isinstance(surface_xyz, torch.Tensor):
        surface_xyz = surface_xyz.detach().cpu().numpy()
    tree = KDTree(atom_xyz, metric="euclidean")
    return tree.query(surface_xyz, k=1, return_distance=False)[:, 0]


def scale_atom(protein_atoms, protein_atoms_res):
    """Use the original name prefixes and class precedence, including CA and SE."""
    trp = ["CD1", "CD2", "CG", "CE2", "CZ2", "CZ2", "CH2", "CZ3", "CE3"]
    phe = ["CZ", "CE1", "CD1", "CG", "CD2", "CE2"]
    tyr = ["CZ", "CE2", "CD2", "CD1", "CE1", "CG"]
    metal = ["NA", "MG", "ZN", "MN", "CA", "FE"]
    rv = [0 for each in protein_atoms]
    for i in range(len(rv)):
        s3 = str(protein_atoms[i])[6:9]
        s2, s1 = s3[:2], s3[:1]
        # C_aromatic:2
        if protein_atoms_res[i] == "TRP" and ((s3 in trp) or (s2 in trp)):
            rv[i] = 2
        elif protein_atoms_res[i] == "PHE" and ((s3 in phe) or (s2 in phe)):
            rv[i] = 2
        elif protein_atoms_res[i] == "TYR" and ((s3 in tyr) or (s2 in tyr)):
            rv[i] = 2
        # metal(NA,K,MG or ZN or MN or CA or FE):9
        elif (s1 == "K") or (s2 in metal):
            rv[i] = 9
        # halogen(CL,IOD):8
        elif (s2 == "CL") or (s3 == "IOD"):
            rv[i] = 8
        # H:0, C_aliphatic:1, N:3, O:4, P:5, S:6, SE:7,
        elif s1 == "H":
            rv[i] = 0
        elif s1 == "C":
            rv[i] = 1
        elif s1 == "N":
            rv[i] = 3
        elif s1 == "O":
            rv[i] = 4
        elif s1 == "S":
            rv[i] = 6
        elif s1 == "P":
            rv[i] = 5
        elif s2 == "SE":
            rv[i] = 7
    return rv


def getAtomType(
    protein_atoms, protein_atoms_res, protein_atoms_coor, surfacePoints, *, nearest=None
):
    """One row per point and ten columns in the original atom class order."""
    if nearest is None:
        nearest = nearest_atom_indices(protein_atoms_coor, surfacePoints)
    types = np.asarray(scale_atom(protein_atoms, protein_atoms_res), dtype=np.int64)
    indices = torch.from_numpy(types[nearest]).view(-1, 1)
    return torch.zeros((len(surfacePoints), 10)).scatter_(1, indices, 1.0)
