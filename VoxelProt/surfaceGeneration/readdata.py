"""Read the headerless feature tables produced by surface generation."""
import csv
import io

import numpy as np
import torch


def _read_matrix(path):
    # The feature writer emits plain, comma-separated numeric columns.
    # Parse as double first, as in Python float(text), then convert once to
    # the default torch dtype. Preserve (N, 1) and (1, M) for single columns/rows.
    with open(path, "rb") as stream:
        raw = stream.read()
    if not raw:
        return torch.Tensor([])
    if b" " not in raw and b"|" not in raw and b"\n\n" not in raw and b"\n\r\n" not in raw:
        try:
            values = np.loadtxt(io.BytesIO(raw), dtype=np.float64, delimiter=",",
                                comments=None, ndmin=2)
        except ValueError:
            pass  # Old files may contain Python-specific numeric syntax.
        else:
            if values.size:
                return torch.from_numpy(values).to(dtype=torch.get_default_dtype())

    # Preserve the original first-space-delimited-field convention for old files.
    with open(path, newline="") as stream:
        rows = csv.reader(stream, delimiter=" ", quotechar="|")
        return torch.Tensor([[float(x) for x in row[0].split(",")] for row in rows])


def readSurfacePts(addSurface):
    return _read_matrix(addSurface)[:, :3]


def readData(addSurface, addKD, addElec, addCandidates, addAtom, *, stacked_candidates=False):
    """Keep the public list of candidate rows unless the caller requests a tensor."""
    surface = _read_matrix(addSurface)
    surfacePoints = surface[:, :3]
    oriented_nor_vector = surface[:, 3:6]
    KD_Hpotential = _read_matrix(addKD)
    elec = _read_matrix(addElec)
    candidate_rows = _read_matrix(addCandidates)
    if candidate_rows.numel() == 0:
        candidates = surfacePoints[:0] if stacked_candidates else []
    elif stacked_candidates:
        # Same cast as int(row[0]), including truncation and repeated entries.
        # Advanced indexing also preserves Python's negative-index behavior.
        candidates = surfacePoints[candidate_rows[:, 0].to(dtype=torch.long)]
    else:
        candidates = [surfacePoints[int(i)] for i in candidate_rows[:, 0].tolist()]
    atomtype = _read_matrix(addAtom)
    return surfacePoints, oriented_nor_vector, KD_Hpotential, elec, atomtype, candidates


def readSI(addSI):
    return _read_matrix(addSI)
