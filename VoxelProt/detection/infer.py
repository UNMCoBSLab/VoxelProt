"""CUDA execution for the batched detector. Only prepared feature tables are accepted."""

from __future__ import annotations

import csv
from copy import copy
import io
import math
import random
import time
from dataclasses import dataclass

import Bio
import numpy as np
import scipy
import sklearn
import torch
from Bio.PDB import PDBParser, Selection
from . import detection_helper as fixed
from .pdb_writer import atoms_to_pdb
from VoxelProt.surface2Octree.dictionary import k
from .read_features import readData, readSI


@dataclass(frozen=True)
class Input:
    atoms: list
    xyz: torch.Tensor
    normals: torch.Tensor
    kh: torch.Tensor
    elec: torch.Tensor
    atomtype: torch.Tensor
    si: torch.Tensor


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def use_cuda(gpu):
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA is unavailable. Activate your CUDA PyTorch environment. No CPU fallback."
        )
    torch.cuda.set_device(gpu)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch.device("cuda", torch.cuda.current_device())


def sync(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def read_inputs(pdb, files):
    structure = PDBParser(QUIET=True).get_structure(pdb.name, str(pdb))
    atoms = [a for a in Selection.unfold_entities(structure, "A") if a.get_parent().get_resname() in k]
    if not atoms:
        raise ValueError("No eligible protein atoms after the original residue filter.")
    xyz, normals, kh, elec, atomtype, _ = readData(*files[:5])
    si = readSI(files[5])
    for name, x, width in zip(
        ("xyz", "normals", "KH", "electrostatic", "atom type", "shape index"),
        (xyz, normals, kh, elec, atomtype, si),
        (3, 3, 2, 1, 10, 1),
    ):
        if not len(xyz) or x.shape != (len(xyz), width) or not torch.isfinite(x).all():
            raise ValueError(f"Invalid {name} table. Found {tuple(x.shape)} for {len(xyz)} points.")
    if not torch.any(si <= 0):
        raise ValueError("No points pass the original shape-index filter. No detection recorded.")
    return Input(atoms, xyz, normals, kh, elec, atomtype, si)


def prepare(module, inputs):
    try:
        counts, starts = module.get_cluster_centroids(inputs.xyz, inputs.si, eps=1.0, min_samples=100)
    except ValueError as problem:
        raise ValueError(
            "DBSCAN could not produce starting clusters with the original settings."
        ) from problem
    if not starts:
        raise ValueError("No valid clusters.")
    cache = module.down_sample(inputs.atoms, inputs.xyz)
    if not cache:
        raise ValueError("The original downsampling rule retained no surface points.")
    tree = fixed.SearchTree(np.array([entry[0] for entry in cache.values()]))
    return counts, starts, cache, tree


def atom_id(atom):
    res = atom.get_parent()
    model, chain = res.get_parent().get_parent(), res.get_parent()
    return (
        model.get_id(),
        chain.get_id(),
        *res.get_id(),
        res.get_resname(),
        atom.get_name(),
        atom.get_altloc(),
        int(atom.get_serial_number()),
    )


def write_final(folder, case_id, pockets):
    """Recreate the original COACH420 folder names and final CSV-formatted info file."""
    directory = folder / "pocket"
    directory.mkdir(parents=True, exist_ok=False)
    if list(pockets) != list(range(len(pockets))) or not pockets:
        raise ValueError("Invalid final pocket ranks")
    with (folder / f"{case_id}_info.txt").open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(["Name", "Energy", "Number"])
        for key, (energy, atoms) in pockets.items():
            if not atoms or not math.isfinite(float(energy)):
                raise ValueError("Empty pocket or nonfinite pocket energy")
            # The original writer reparents each atom. Keep the live cache intact.
            atoms_to_pdb([copy(a) for a in atoms], str(directory / f"pocket{key + 1}.pdb"))
            w.writerow([f"Pocket{key + 1}", energy, len(atoms)])


def write_scores(path, cache):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["point", "x", "y", "z", "atom", "visited", "label", "score"])
        for index, (xyz, atom, label, score) in cache.items():
            seen = label != 2
            writer.writerow(
                [
                    index,
                    *xyz,
                    repr(atom_id(atom)),
                    int(seen),
                    int(label) if seen else "",
                    float(score) if seen else "",
                ]
            )


def load_weights(contents):
    state = torch.load(io.BytesIO(contents), map_location="cpu", weights_only=True)
    state = state.get("model_state", state)
    if not state or not all(torch.is_tensor(t) for t in state.values()):
        raise ValueError("Expected a ResNet state dictionary or model_state")
    return state


class Detector:
    def __init__(self, contents, gpu, batch, seed):
        self.device = use_cuda(gpu)
        self.seed = seed
        self.batch = batch
        seed_all(seed)
        # Keep the clean CPU state separate from the CUDA model, including BatchNorm buffers.
        self.weights = load_weights(contents)
        self.model = fixed.from_state(self.weights, self.device)
        for key, tensor in self.model.state_dict().items():
            initial = self.weights[key]
            if (
                tensor.device != self.device
                or tensor.dtype != initial.dtype
                or not torch.equal(tensor.cpu(), initial)
            ):
                raise ValueError(f"Incorrect weights or device for {key}")
        self.environment = {
            "pytorch": str(torch.__version__),
            "gpu": torch.cuda.get_device_name(self.device),
            "cuda": str(torch.version.cuda),
            "tensors": len(self.weights),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "sklearn": sklearn.__version__,
            "biopython": Bio.__version__,
            "device": str(self.device),
        }
        print(
            f"PyTorch {torch.__version__}, {self.device}, {self.environment['gpu']}. "
            f"Strict checkpoint load passed for {len(self.weights)} tensors.",
            flush=True,
        )

    def detect(self, paths, case, stage):
        # Restore every buffer before each protein, including after a failed or interrupted run.
        self.model.load_state_dict(self.weights, strict=True)
        self.model.train()
        seed_all(self.seed)
        sync(self.device)
        start = time.perf_counter()
        data = read_inputs(paths[0], paths[1:])
        t_read = time.perf_counter()
        counts, centers, cache, tree = prepare(fixed, data)
        features = fixed.combined(data)
        sync(self.device)
        t_prepared = time.perf_counter()
        with torch.no_grad():
            phases = fixed.two_phases(
                self.model, tree, cache, data, centers, features, self.batch, self.device
            )
        sync(self.device)
        end = time.perf_counter()
        if len(phases) != 2 or any(not phase[2] for phase in phases):
            raise RuntimeError("Missing phase or empty detection result")
        seen = sum(row[2] != 2 for row in cache.values())
        if not seen or not all(math.isfinite(float(row[3])) for row in cache.values() if row[2] != 2):
            raise RuntimeError("No visited points or nonfinite selection score")
        metrics = []
        for cutoff, _, result in phases:
            energies = [float(energy) for energy, _ in result.values()]
            if not math.isfinite(float(cutoff)) or not all(map(math.isfinite, energies)):
                raise RuntimeError("Nonfinite search cutoff or energy")
            metrics.append({"cutoff": float(cutoff), "energies": energies, "pockets": len(energies)})
        write_final(stage / f"{case}_out", case, phases[-1][2])
        write_scores(stage / "points.csv", cache)
        return {
            "surface_points": len(data.xyz),
            "protein_atoms": len(data.atoms),
            "clusters": len(counts),
            "downsampled": len(cache),
            "visited": seen,
            "views": 10 * seen,
            "queries": tree.calls,
            "phase1": metrics[0]["pockets"],
            "phase2": metrics[1]["pockets"],
            "cutoff1": metrics[0]["cutoff"],
            "cutoff2": metrics[1]["cutoff"],
            "phases": metrics,
            "read_s": t_read - start,
            "preparation_s": t_prepared - t_read,
            "search_s": end - t_prepared,
            "detection_s": end - t_read,
            "write_s": time.perf_counter() - end,
        }

    @staticmethod
    def cleanup():
        import gc

        gc.collect()
        torch.cuda.empty_cache()
