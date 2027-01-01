"""VoxelProt two-phase detection. Each protein starts with fresh in-memory point scores."""

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree
from sklearn.cluster import DBSCAN

from .vdwEnergy import atom2vdwatom, charge_ff19SB, ff18SB

from .common import compute_euc_dist
from .octree import Octree
from .octree_merge import merge_octrees
from .points_SAS import Points
from .ResNet import ResNet


def load_model(checkpoint, device="cuda"):
    state = torch.load(Path(checkpoint), map_location="cpu", weights_only=True)
    return from_state(state.get("model_state", state), device)


def from_state(state, device):
    net = ResNet(channel_in=16, num_classes=2)
    net.load_state_dict(state, strict=True)
    # The original detector did not freeze its BatchNorm layers.
    return net.to(device).train()


def octforest_rotated(
    center, surfacePoints, oriented_nor_vector, combined_features, device="cuda", length=16
):
    cloud = Points(center, surfacePoints, oriented_nor_vector, combined_features, device, length)
    result = []

    def append_view():
        tree = Octree(device=device, depth=4)
        tree.build_octree(cloud)
        tree.build_neigh()
        result.append(tree)

    # Keep the fourth x and y turns. Recreating the cloud between axes changes rounding.
    for _ in range(4):
        append_view()
        cloud.rotate(90, "x")
    for _ in range(3):
        cloud.rotate(90, "y")
        append_view()
    cloud.rotate(90, "y")
    for _ in range(3):
        cloud.rotate(90, "z")
        append_view()
    return result


@torch.no_grad()
def batch_prediction_points(model, groups, device="cuda"):
    if not groups or any(len(group) != 10 for group in groups):
        raise ValueError("Expected ten rotated octrees for every point.")
    forest = merge_octrees([view for group in groups for view in group])
    logits = model(forest)
    if logits.shape != (len(groups) * 10, 2):
        raise ValueError("Unexpected model output shape.")
    # Keep each (1,2) log_softmax and Python math.exp from the oldest helper.
    # float32 softmax can fall on the other side of a strict cutoff.
    logs = torch.cat([F.log_softmax(pair, dim=1) for pair in logits.split(1)])
    arg = logits.argmax(1).reshape(-1, 10).cpu().tolist()
    logp = logs[:, 1].reshape(-1, 10).cpu().tolist()
    if not np.isfinite(logp).all():
        raise FloatingPointError("Nonfinite model predictions.")
    labels = [int(sum(row) >= 5) for row in arg]
    scores = [
        max((math.exp(p) for yes, p in zip(row, lp) if yes), default=0.0)
        for row, lp in zip(arg, logp)
    ]
    return labels, scores


def search_pred_binding_site(
    model,
    point_tree,
    detected_center,
    gap,
    down_sampled_index_2_surPts_atomId,
    surface_points,
    oriented_nor_vector,
    combined_features,
    prob_cut_off,
    point_batch_size=4,
    device="cuda",
    length=16,
):
    if point_batch_size < 1:
        raise ValueError("point_batch_size must be positive.")
    cache = down_sampled_index_2_surPts_atomId
    indices = point_tree.query_ball_point(detected_center, gap)
    missing = [i for i in indices if cache[i][2] == 2]
    for start in range(0, len(missing), point_batch_size):
        chunk = missing[start : start + point_batch_size]
        groups = [
            octforest_rotated(
                torch.tensor(point_tree.data[i]),
                surface_points,
                oriented_nor_vector,
                combined_features,
                device,
                length,
            )
            for i in chunk
        ]
        labels, scores = batch_prediction_points(model, groups, device)
        for i, label, score in zip(chunk, labels, scores):
            cache[i] = (cache[i][0], cache[i][1], label, score)
        del groups
    # The active original checks the maximum positive-view probability only.
    # Preserve the KD-tree traversal order, including interleaved cache hits.
    return [cache[i][1] for i in indices if cache[i][3] > prob_cut_off], cache


def get_cluster_centroids(surfacePoints, si3, eps=1.0, min_samples=100):
    # Use scale-three shape indices for the original filter.
    X = (
        surfacePoints[si3.reshape(1, si3.shape[0])[0] <= 0].cpu().numpy()
    )  # X represents the surface points with SI<=0.0
    # Preserve the original DBSCAN inputs.
    db = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(X)
    # get all surface points within each cluster
    labels = sorted(set(db) - {-1})
    if not labels:
        raise ValueError("All eligible surface points were classified as noise.")
    clusters = [torch.tensor(X[db == lbl], dtype=torch.float32) for lbl in labels]

    centroids = []
    num_in_cluster = []
    for i, pts in enumerate(clusters):
        centroid = pts.mean(dim=0)
        centroids.append(centroid.tolist())
        num_in_cluster.append(pts.shape[0])
    pairs = sorted(zip(num_in_cluster, centroids), key=lambda x: x[0], reverse=True)
    sorted_nums, sorted_centroids = map(list, zip(*pairs))
    return sorted_nums, sorted_centroids


def down_sample(protein_atoms, surface_points, cutoff=3.0):
    """
    For each surface point, find its nearest protein atom within cutoff
    then for each atom, the single closest surface point.

    Returns:
        dict mapping  index -> (down_sampled_surface_points, Atom, 2, 0.0),
        where 0:no 1:yes 2:unvisited; float: this is the probbility
    """

    atom_coords = np.vstack([atom.get_coord() for atom in protein_atoms])
    surf_pts = np.asarray(surface_points)
    tree = cKDTree(atom_coords)
    closest_distances, indices = tree.query(surf_pts)
    atomId_surPts_dict = dict()
    for i in range(len(indices)):
        index = indices[i]  # like 135
        atomId = protein_atoms[index]  # like CA

        dist = closest_distances[i]  # like 1.60350084

        surface_point = surf_pts[i]
        if dist > cutoff:
            continue

        if not (atomId in atomId_surPts_dict):
            atomId_surPts_dict[atomId] = (surface_point, dist)
        else:
            if atomId_surPts_dict[atomId][1] > dist:
                atomId_surPts_dict[atomId] = (surface_point, dist)
    index_surPts_atomId = dict()
    for i, (atom, (coord_array, distance)) in enumerate(atomId_surPts_dict.items()):
        index_surPts_atomId[i] = (tuple(coord_array.tolist()), atom, 2, 0)

    return index_surPts_atomId


def update_detected_center(pred_binding_site):
    """return the new detected_center and center_pre"""
    new_detected_center = np.vstack([atom.get_coord() for atom in pred_binding_site])

    return new_detected_center.mean(axis=0)


def update_centroids(energy_candidates, old_centroids):

    new_candidates = group_candidates_by_min_energy(energy_candidates)
    new_sorted_centroids = []
    for key, value in new_candidates.items():
        index = value[0]
        new_sorted_centroids.append(old_centroids[index])

    if len(new_sorted_centroids) == 0:
        return old_centroids

    return new_sorted_centroids


def group_candidates_by_min_energy(energy_candidates):
    """
    Given a mapping from candidate → list of energy scores,
    reduces each candidate to its minimum energy, then inverts
    that mapping to group candidates by their min energy.
    """
    energy_candidates = {key: min(value) for key, value in energy_candidates.items()}
    grouped = defaultdict(list)
    for key, val in energy_candidates.items():
        grouped[val].append(key)

    for val in grouped:
        grouped[val].sort()

    return {e: grouped[e] for e in sorted(grouped)}


def collapse_and_sort_by_energy(output_dict):
    """
    Given a dict mapping arbitrary keys to (score, atoms) tuples,
    collapse entries with identical scores (keeping the first one),
    sort by score ascending, and re-index from 0 upwards.
    """

    seen = {}
    for _, (score, atoms) in output_dict.items():
        s = float(score)
        if s not in seen:
            seen[s] = atoms
    sorted_scores = sorted(seen.items(), key=lambda kv: kv[0])

    return {new_idx: (score, atoms) for new_idx, (score, atoms) in enumerate(sorted_scores)}


def split_cube(center):
    """Given a center (x, y, z), creates a cube of side 16 Å
    centered at that point, divides it into divisions^3 equal subcubes,
    and returns a list of the 8 corner coordinates for each subcube.
    """
    length = 16.0
    divisions = 4

    cx, cy, cz = center
    half = length / 2.0
    step = length / divisions

    xs = [cx - half + i * step for i in range(divisions + 1)]
    ys = [cy - half + i * step for i in range(divisions + 1)]
    zs = [cz - half + i * step for i in range(divisions + 1)]

    subcubes = []
    for i in range(divisions):
        for j in range(divisions):
            for k in range(divisions):
                x0, x1 = xs[i], xs[i + 1]
                y0, y1 = ys[j], ys[j + 1]
                z0, z1 = zs[k], zs[k + 1]

                corners = [
                    (x0, y0, z0),
                    (x1, y0, z0),
                    (x0, y1, z0),
                    (x0, y0, z1),
                    (x1, y1, z0),
                    (x1, y0, z1),
                    (x0, y1, z1),
                    (x1, y1, z1),
                ]
                subcubes.append(corners)
    flat = [corner for cube in subcubes for corner in cube]

    return np.array(flat)


PROBE_PARAMS = {
    "C_sp3": (0.1094, 3.399, 0.0),
    "O_sp3": (0.2104, 3.000, -0.66),
    "H_polar": (0.0157, 2.500, 0.33),
    "O_carboxyl": (0.2104, 3.000, -1.0),
    "N": (0.1700, 3.250, 1.00),
    "C_aromatic": (0.0860, 3.400, -0.12),
}


def load_site_parameters(atoms):
    # Retain the coordinate dtype used by Bio.PDB and the old NumPy arithmetic.
    coords = np.array([atom.get_coord() for atom in atoms])
    keys = [(atom.get_parent().get_resname(), atom.get_name()) for atom in atoms]
    sigma, eps = np.asarray(
        [ff18SB.get(atom2vdwatom[key], (0.1, 3.5)) for key in keys], dtype=np.float64
    ).T
    charge = np.array([charge_ff19SB.get(key, 0.0) for key in keys], dtype=np.float64)
    return coords, eps, sigma, charge


def compute_probe_energy(pred_binding_site, probe_pos, probe_types=tuple(PROBE_PARAMS), r_min=1e-3):
    """Reuse the same 512 corners, distance matrix and parameters for the six probes."""
    coords, eps, sigma, charges = load_site_parameters(pred_binding_site)
    pts = split_cube(probe_pos)
    distances, _ = cKDTree(coords).query(pts, k=1)
    pseudo = pts[distances >= 4.0]
    if not len(pseudo):
        return float("nan")  # original mean of the empty array
    delta = coords[None, :, :] - pseudo[:, None, :]
    r = np.sqrt(np.maximum(np.sum(delta**2, axis=2), r_min**2))
    total = 0
    for kind in probe_types:
        probe_eps, probe_sigma, probe_charge = PROBE_PARAMS[kind]
        eps_mix = np.sqrt(eps * probe_eps)
        sigma_mix = 0.5 * (sigma + probe_sigma)
        sr6 = (sigma_mix / r) ** 6
        lj = 4 * eps_mix * (sr6**2 - sr6)
        coul = 332.0636 * probe_charge * charges / (1.0 * r)
        # Keep the two reductions separate, then average the rows in their original order.
        total += (lj.sum(axis=1) + coul.sum(axis=1)).mean()
    return total / len(probe_types)


class SearchTree:
    """Bound a stalled run without returning substitute predictions."""

    def __init__(self, values, max_queries=1_000_000):
        self.tree = cKDTree(values)
        self.data = self.tree.data
        self.max_queries = max_queries
        self.calls = 0

    def query_ball_point(self, *args, **kwargs):
        self.calls += 1
        if self.calls > self.max_queries:
            raise RuntimeError("Search did not converge. Stopped without recording a match.")
        return self.tree.query_ball_point(*args, **kwargs)


def search(
    prob_cut_off,
    sorted_centroids,
    model,
    point_tree,
    down_sampled_index_2_surPts_atomId,
    surface_points,
    oriented_nor_vector,
    combined_features,
    point_batch_size=4,
    detection_radias=15,
    device="cuda",
):
    """Keep the decrement before each round and the original strict comparisons."""
    if not len(sorted_centroids):
        raise ValueError("No starting centroids.")
    output, energies = {}, {}
    cache = down_sampled_index_2_surPts_atomId
    while not output:
        prob_cut_off -= 0.01
        for i, start in enumerate(sorted_centroids):
            gap, center = 3, start
            while gap < detection_radias:
                selected, cache = search_pred_binding_site(
                    model,
                    point_tree,
                    center,
                    gap,
                    cache,
                    surface_points,
                    oriented_nor_vector,
                    combined_features,
                    prob_cut_off,
                    point_batch_size=point_batch_size,
                    device=device,
                    length=16,
                )
                if not selected:
                    break
                previous = center
                center = update_detected_center(selected)
                if compute_euc_dist(center, previous) < 0.1:
                    if gap >= 9:
                        e = compute_probe_energy(selected, center)
                        energies.setdefault(i, []).append(e)
                        if i not in output or output[i][0] > e:
                            output[i] = (e, selected)
                    gap += 1
        if not output and prob_cut_off < 0:
            raise RuntimeError("No reachable pocket even with all points eligible.")
    return (
        cache,
        update_centroids(energies, sorted_centroids),
        prob_cut_off,
        collapse_and_sort_by_energy(output),
    )


def combined(inputs):
    return torch.cat([inputs.kh, inputs.elec, inputs.atomtype], dim=1)


def two_phases(model, tree, cache, inputs, starts, features, batch_size, device):
    records = []
    threshold = 1.0
    for phase in (1, 2):
        if phase == 2:
            threshold -= 0.1
        cache, starts, threshold, pockets = search(
            threshold,
            starts,
            model,
            tree,
            cache,
            inputs.xyz,
            inputs.normals,
            features,
            point_batch_size=batch_size,
            device=device,
        )
        records.append((threshold, starts, pockets))
    return records
