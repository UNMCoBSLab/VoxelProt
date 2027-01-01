"""I/O for trusted local VoxelProt octree pickles."""
import io
import pickle

import torch


def saveOctree(octree, inputName):
    with open(inputName, "wb") as stream:
        pickle.dump(octree, stream)


class _CPUReader(pickle.Unpickler):
    """Map tensor storage to CPU when opening a CUDA-generated octree on CPU."""

    def find_class(self, module, name):
        if (module, name) == ("torch.storage", "_load_from_bytes"):
            return _storage_on_cpu
        return super().find_class(module, name)


def _storage_on_cpu(data):
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)


def readOctree(inputName, device=None):
    """Read only trusted files. Python pickle can execute arbitrary code."""
    target = torch.device(device) if device is not None else None
    with open(inputName, "rb") as stream:
        if target is not None and target.type == "cpu":
            tree = _CPUReader(stream).load()
        else:
            tree = pickle.load(stream)
    if target is None:
        return tree
    # Keep the original placement of the small count tables on CPU.
    tree.device = str(target)
    for key in ("shuffle_keys", "label", "neighs", "points", "normals", "features"):
        levels = getattr(tree, key)
        for index, value in enumerate(levels):
            if torch.is_tensor(value):
                levels[index] = value.to(target)
    for key in ("parent_table", "child_table"):
        value = getattr(tree, key, None)
        if torch.is_tensor(value):
            setattr(tree, key, value.to(target))
    return tree
