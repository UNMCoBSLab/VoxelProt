"""Generate the seven VoxelProt surface CSVs in reference order."""

import csv
import os
import random
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from Bio.PDB import PDBParser, Selection
from gridData import Grid
from tqdm import tqdm

if __package__:
    from .atomtype import getAtomType, nearest_atom_indices
    from .dictionary import k, Kyte_Doolittle
    from .electrostatics import getPoiBol
    from .helpers import feathers2CSV
    from .hydrogen_bond_potential import computeCharge
    from .hydropathy_info import getKD
    from .surfaceSAS import cal_atomtype_radius, createSurface
else:
    from atomtype import getAtomType, nearest_atom_indices
    from dictionary import k, Kyte_Doolittle
    from electrostatics import getPoiBol
    from helpers import feathers2CSV
    from hydrogen_bond_potential import computeCharge
    from hydropathy_info import getKD
    from surfaceSAS import cal_atomtype_radius, createSurface


def _list_path(filename):
    options = (
        Path.cwd() / "VoxelProt/dataset",
        Path(__file__).resolve().parent.parent / "dataset",
        Path.home() / "VoxelProt/dataset",
    )
    return next((d / filename for d in options if (d / filename).is_file()), options[0] / filename)


def _file_dataset(filename, prefix, pdb_address, feature_address, dx_address, slice_index):
    with _list_path(filename).open(newline="") as f:
        stems = [prefix + row[0] for row in csv.reader(f) if row]
    for name in tqdm(stems[slice(*slice_index)]):
        SESfea2CSV(
            name,
            str(Path(pdb_address) / name),
            feature_address,
            str(Path(dx_address) / (name[:-4] + ".pqr.dx")),
        )


def SESGeneration_chen11(pdb_address, feature_address, dx_address, slice_index):
    _file_dataset(
        "chen11-prt2lig.csv", "prot_", pdb_address, feature_address, dx_address, slice_index
    )


def SESGeneration_jointed(pdb_address, feature_address, dx_address, slice_index):
    _file_dataset("jointed-prt2lig.csv", "", pdb_address, feature_address, dx_address, slice_index)


def SESGeneration_coach420(pdb_address, feature_address, dx_address, slice_index):
    _file_dataset(
        "coach420_all-prt2lig.csv", "", pdb_address, feature_address, dx_address, slice_index
    )


def SESGeneration_HOLO4K(pdb_address, feature_address, dx_address, slice_index):
    _file_dataset("HOLO4K-prot2lig.csv", "", pdb_address, feature_address, dx_address, slice_index)


def SESGeneration(
    pdb_address,
    feature_address,
    dx_address,
    slice_index,
    csv_type="masif_data",
    *,
    list_file=None,
    device=None,
    seed=None,
    all_atoms=False,
):
    """Retain input order and use the last chain for a repeated protein ID."""
    lists = {
        "masif_data": "pdb_list_experiments.csv",
        "coach": "coach420_cofactor.csv",
        "chen": "chen_cofactor.csv",
    }
    source = Path(list_file) if list_file else _list_path(lists[csv_type])
    data = {}
    with source.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.reader(f):
            if not row:
                continue
            parts = row[0].split("_")
            data[parts[0]] = parts[1]
    for offset, (pid, chain) in enumerate(tqdm(list(islice(data.items(), *slice_index)))):
        stem = f"prot_{pid}_{chain}"
        if seed is not None:
            current = seed + offset
            random.seed(current)
            np.random.seed(current)
            torch.manual_seed(current)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(current)
        SESfea2CSV(
            pid,
            str(Path(pdb_address) / (stem + ".pdb")),
            feature_address,
            str(Path(dx_address) / (stem + ".pqr.dx")),
            device=device,
            all_atoms=all_atoms,
        )


def SESfea2CSV(pdbId, pdb_address, feature_address, dx_address, *, device=None, all_atoms=False):
    """Generate one surface. Use the uploaded residue list by default."""
    structure = PDBParser(QUIET=True).get_structure(pdbId, os.fspath(pdb_address))
    atoms = Selection.unfold_entities(structure, "A")
    protein_atoms = (
        atoms if all_atoms else [atom for atom in atoms if atom.get_parent().get_resname() in k]
    )
    if not protein_atoms:
        raise ValueError(f"{pdbId}: no atoms available after residue selection")
    names = [a.get_parent().get_resname() for a in protein_atoms]
    missing = sorted(set(names).difference(Kyte_Doolittle))
    if missing:
        raise ValueError(f"{pdbId}: no Kyte_Doolittle values for {missing}")
    xyz = np.array([a.get_coord() for a in protein_atoms])
    types = cal_atomtype_radius(protein_atoms)
    options = {} if device is None else {"device": device}
    points, candidates, shape, normals, shape3 = createSurface(
        xyz, types, sup_sampling=5, scales=[1.5], batch=None, **options
    )
    out = Path(feature_address)
    # The first three surfaceNormals columns already contain the point coordinates.
    surface = torch.cat((points, normals), 1).cpu()
    points_cpu = surface[:, :3].contiguous()
    feathers2CSV(surface, out / "surfaceNormals", pdbId)
    feathers2CSV(candidates.cpu(), out / "candidates", pdbId)
    feathers2CSV(shape.cpu(), out / "shape_index", pdbId)
    feathers2CSV(shape3.cpu(), out / "shape_index3", pdbId)
    electro = getPoiBol(Grid(os.fspath(dx_address)), points_cpu)
    feathers2CSV(electro, out / "electro_info", pdbId)

    # All three features query the same unmodified coordinates in this version.
    coords = torch.from_numpy(xyz)
    nearest = nearest_atom_indices(coords, points_cpu)
    labels = getAtomType(protein_atoms, names, coords, points_cpu, nearest=nearest)
    feathers2CSV(labels, out / "atomtype", pdbId)
    kd = getKD(coords, names, points_cpu, nearest=nearest)
    charge = computeCharge(points_cpu, coords, protein_atoms, nearest=nearest)
    feathers2CSV(torch.cat((kd, charge), 1), out / "KH", pdbId)
