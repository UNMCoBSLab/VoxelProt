"""Hydrogen-bond potential with the original Biopython angle calculation."""

import numpy as np
import torch
from Bio.PDB import NeighborSearch
from Bio.PDB.vectors import Vector, calc_angle

if __package__:
    from .atomtype import nearest_atom_indices
    from .dictionary import polarHydrogens, donorAtom, acceptorAngleAtom
else:
    from atomtype import nearest_atom_indices
    from dictionary import polarHydrogens, donorAtom, acceptorAngleAtom


def computeAngleDeviation(a, b, c, theta):
    """Compute the absolute value of the deviation from theta
    Args:
        a, b and c: the corr of points
        theta: the ideal theta are based on data

    Returns:
        angle(pi)
    """
    return abs(calc_angle(Vector(a), Vector(b), Vector(c)) - theta)


def computeSatisfied_CO_HN(atoms):
    """Compute the list of backbone C=O:H-N that are satisfied. These will be ignored.
    Args:
        atoms(list):(N,3) the coor of each protein atoms

    Returns:
        satisfied_CO(set):
        satisfied_HN(set):
    """

    ns = NeighborSearch(atoms)
    satisfied_CO = set()
    satisfied_HN = set()

    for atom1 in atoms:
        res1 = atom1.get_parent()
        if atom1.get_id() == "O":
            neigh_atoms = ns.search(atom1.get_coord(), 3, level="A")
            for atom2 in neigh_atoms:
                if atom2.get_id() == "H":
                    res2 = atom2.get_parent()
                    # Ensure they belong to different residues.
                    if res2.get_id() != res1.get_id():
                        # Compute the angle N-H:O, ideal value is 160
                        angle_N_H_O_dev = computeAngleDeviation(
                            res2["N"].get_coord(),
                            atom2.get_coord(),
                            atom1.get_coord(),
                            16 * np.pi / 18,
                        )
                        # Compute angle H:O=C, ideal value is 150
                        angle_H_O_C_dev = computeAngleDeviation(
                            atom2.get_coord(),
                            atom1.get_coord(),
                            res1["C"].get_coord(),
                            15 * np.pi / 18,
                        )
                        ## Allowed deviations:
                        if (
                            angle_N_H_O_dev <= 3 * np.pi / 18
                            and angle_H_O_C_dev <= 5.5 * np.pi / 18
                        ):
                            satisfied_CO.add(res1.get_id())
                            satisfied_HN.add(res2.get_id())

    return satisfied_CO, satisfied_HN


def isPolarHydrogen(atom_name, res_type):
    """
    to determine if a hydrogen atom in a residue is polar hydrogen or not
    Args:
        atom_name: hydrogen atom's name, "HZ1"
        res_type: residue name,like "VAL"

    Returns:
        True or False
    """
    if res_type in polarHydrogens:
        if atom_name in polarHydrogens[res_type]:
            return True
    else:
        return False


def isAcceptorAtom(atom_name, res):
    """
    to determine if a atom in a residue is acceptor or not, like 'O' and nitrogen in "HIS"
    Args:
        atom_name: hydrogen atom's name, "HZ1"
        res: a Residue object
    Returns:
        True or False
    """
    if atom_name.startswith("O"):
        return True
    else:
        if res.get_resname() == "HIS":
            if atom_name == "ND1" and "HD1" not in res:
                return True
            if atom_name == "NE2" and "HE2" not in res:
                return True
    return False


def computeAnglePenalty(angle_deviation, std_dev):
    """
    to determine angle_deviation from ideal value.
    Args:
        angle_deviation: angel deviation
        std_dev: default to pi
    Returns:
        a penalty value to each point to show its hydrogen potential
    """
    return max(0.0, 1.0 - (angle_deviation / std_dev) ** 2)


def computeChargeHelper(atom_name, res, v):
    """
    Compute the charge of a surface point v.
    Args:
        atom_name: hydrogen atom's name, "HZ1"
        res: a Residue object
        v(numpy): the coor of a surface point
    Returns:
        Charge
    """

    res_type = res.get_resname()
    # check if it is a polar hydrogen
    if isPolarHydrogen(atom_name, res_type):
        donor_atom = donorAtom[atom_name]
        a = res[donor_atom].get_coord()  # N/O
        b = res[atom_name].get_coord()  # H

        # Donor-H is always 180.0 degrees, = pi
        angle_deviation = computeAngleDeviation(a, b, v, np.pi)
        angle_penalty = computeAnglePenalty(angle_deviation, 18 * np.pi / 18)
        return 1.0 * angle_penalty

    elif isAcceptorAtom(atom_name, res):
        acceptor_atom = res[atom_name]
        b = acceptor_atom.get_coord()
        try:
            a = res[acceptorAngleAtom[atom_name]].get_coord()
        except (KeyError, IndexError):
            return 0.0
        # 120 degress for acceptor
        angle_deviation = computeAngleDeviation(a, b, v, 2 * np.pi / 3)
        angle_penalty = computeAnglePenalty(angle_deviation, 18 * np.pi / 18)
        return -1.0 * angle_penalty
    return 0.0


def computeCharge(surfacePoints, protein_atoms_coor, protein_atoms, *, nearest=None):
    """Look up eligibility once per atom and evaluate contributing points in order."""
    satisfied_CO, satisfied_HN = computeSatisfied_CO_HN(protein_atoms)
    if nearest is None:
        nearest = nearest_atom_indices(protein_atoms_coor[:, :3], surfacePoints)
    # Keep the source's chain-aware residue table and residue-ID-only satisfied sets.
    residues = {}
    for atom in protein_atoms:
        res = atom.get_parent()
        chain = res.get_parent().get_id()
        residues[(" " if chain == "" else chain, res.get_id())] = res

    active = np.zeros(len(protein_atoms), dtype=bool)
    sites = [None] * len(protein_atoms)
    for i, atom in enumerate(protein_atoms):
        name = atom.get_id()
        rid = atom.get_parent().get_id()
        chain = atom.get_full_id()[2]
        if (name == "H" and rid in satisfied_HN) or (name == "O" and rid in satisfied_CO):
            continue
        res = residues[(" " if chain == "" else chain, rid)]
        if isPolarHydrogen(name, res.get_resname()) or isAcceptorAtom(name, res):
            sites[i] = (name, res)
            active[i] = True

    points = (
        surfacePoints.detach().cpu().numpy()
        if isinstance(surfacePoints, torch.Tensor)
        else np.asarray(surfacePoints)
    )
    charge = np.zeros(len(points), dtype=np.float64)
    for i in np.flatnonzero(active[nearest]):
        name, res = sites[nearest[i]]
        charge[i] = computeChargeHelper(name, res, points[i])
    return torch.from_numpy(charge).view(-1, 1)
