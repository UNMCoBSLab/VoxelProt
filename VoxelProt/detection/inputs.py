"""Read the VoxelProt Zenodo archives without extracting the full dataset."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
from contextlib import ExitStack
from pathlib import Path
from zipfile import ZipFile


def list_name(dataset, split):
    if dataset == "COACH420":
        return f"coach420_{split}-prt2lig.csv"
    return f"HOLO4K_{split}-prot2lig.csv"


def read_list(raw, dataset):
    """Keep the order and chain identifiers of the benchmark list."""
    cases = {}
    pattern = (
        r"prot_([a-zA-Z0-9]{4})([a-zA-Z0-9])\.pdb"
        if dataset == "COACH420"
        else r"prot_([a-zA-Z0-9]{4})\.pdb"
    )
    for row in csv.reader(io.StringIO(raw.decode("utf-8-sig"))):
        if not row:
            continue
        match = re.fullmatch(pattern, row[0])
        if match is None:
            raise ValueError(f"Unexpected {dataset} protein name {row[0]!r}")
        case = match[1].upper()
        if dataset == "COACH420":
            case += "_" + match[2]
        if case in cases:
            raise ValueError(f"Duplicate protein {case} in the split")
        cases[case] = row[0]
    if not cases:
        raise ValueError("Empty detection list")
    return cases


def locate(source, dataset):
    """Accept an archive directory, one of its numbered parts or an extracted dataset."""
    path = source.expanduser().resolve()
    prefix = f"VoxelProt_{dataset}_part"
    if path.is_file():
        if not re.fullmatch(prefix + r"\d{3}\.zip", path.name):
            raise ValueError(f"Provide {prefix}001.zip or the directory containing the ZIPs.")
        return path.parent, True
    candidates = []
    for root in dict.fromkeys([path, path / dataset, path / dataset.lower()]):
        if (root / "split_proteins").is_dir():
            candidates.append((root, False))
        if (root / f"{prefix}001.zip").is_file():
            candidates.append((root, True))
        if root == path and candidates:
            break
    if len(candidates) != 1:
        raise ValueError(
            f"Expected one {dataset} input set in {path}. Set --data to the numbered ZIP or extracted folder."
        )
    return candidates[0]


class Inputs:
    """Open the archives once and copy only the current PDB and grid to temporary storage."""

    def __init__(self, source, dataset, split):
        self.root, self.zipped = locate(source, dataset)
        self.dataset = dataset
        self.split = split
        self.release = None
        self.hashes = {}
        self.members = {}
        self.stack = ExitStack()

    def __enter__(self):
        try:
            if self.zipped:
                self._index()
            key = f"{self.dataset}/dataset/{list_name(self.dataset, self.split)}"
            raw = self._read_small(key)
            self.cases = read_list(raw, self.dataset)
            self.list_hash = hashlib.sha256(raw).hexdigest()
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        self.stack.close()

    def _register(self, path):
        z = self.stack.enter_context(ZipFile(path))
        for info in z.infolist():
            if info.is_dir():
                continue
            if info.filename in self.members:
                raise ValueError(f"Duplicate archive member {info.filename}")
            self.members[info.filename] = z

    def _read_small(self, key):
        if self.size(key) <= 0:
            raise ValueError(
                f"Missing {key}. Include the matching metadata ZIP and numbered parts."
            )
        if self.size(key) > 128 * 1024**2:
            raise ValueError(f"Unexpected metadata size for {key}")
        with self.open(key) as stream:
            raw = stream.read()
        if key in self.hashes and hashlib.sha256(raw).hexdigest() != self.hashes[key]:
            raise ValueError(f"Metadata checksum failed for {key}")
        return raw

    def _index(self):
        name = self.dataset
        parts = sorted(self.root.glob(f"VoxelProt_{name}_part[0-9][0-9][0-9].zip"))
        count = 0
        expected = None
        primary_list = None
        for index, path in enumerate(parts, 1):
            if path.name != f"VoxelProt_{name}_part{index:03d}.zip":
                raise ValueError(f"Missing {name} part {index:03d}")
            self._register(path)
            meta = json.loads(self._read_small(f"{name}/metadata/part_{index:03d}.json"))
            if index == 1:
                self.release = meta["release"]
                primary_list = meta["list"]
                expected = meta["included"]
            if (
                meta["format"] != "voxelprot-detection-inputs-v1"
                or meta["dataset"] != name
                or meta["release"] != self.release
                or meta["part"] != index
                or meta["list"] != primary_list
                or meta["first"] != count
                or meta["included"] != expected
                or meta["stop"] != count + len(meta["records"])
            ):
                raise ValueError(f"Mismatched dataset or part manifest in {path}")
            count = meta["stop"]
            self.hashes.update(meta["sha256"])
        if count != expected:
            raise ValueError(
                f"Incomplete {name} download. Found {count} of {expected} listed proteins. Check all numbered ZIPs."
            )
        labels = self.root / f"VoxelProt_{name}_metadata.zip"
        if labels.is_file():
            self._register(labels)
            meta = json.loads(self._read_small(f"{name}/metadata/benchmark_manifest.json"))
            if (
                meta["format"] != "voxelprot-benchmark-metadata-v1"
                or meta["benchmark"] != name
                or meta["input_release"] != self.release
            ):
                raise ValueError(f"Metadata and data ZIPs belong to different releases of {name}")
            if self.hashes.get(primary_list) != meta["primary_list_sha256"]:
                raise ValueError(
                    "The selected metadata ZIP does not match the primary protein list."
                )
            self.hashes.update(meta["sha256"])

    def size(self, key):
        if self.zipped:
            archive = self.members.get(key)
            return -1 if archive is None else archive.getinfo(key).file_size
        path = self.root / key.split("/", 1)[1]
        return path.stat().st_size if path.is_file() else -1

    def open(self, key):
        if self.zipped:
            return self.members[key].open(key)
        return (self.root / key.split("/", 1)[1]).open("rb")

    def plan(self, only):
        if only and only not in self.cases:
            raise ValueError(f"{only} is not in the {self.dataset} {self.split} split.")
        chosen = {only: self.cases[only]} if only else self.cases
        rows = {}
        for case, pdb in chosen.items():
            protein = f"{self.dataset}/split_proteins/{pdb}"
            grid = f"{self.dataset}/dx_outputs/{pdb[:-4]}.pqr.dx"
            status, reason = "pending", ""
            if self.size(grid) <= 0:
                status, reason = "skipped_no_dx", f"Missing or empty {grid}"
            elif self.size(protein) <= 0:
                status, reason = "missing", f"Missing or empty {protein}"
            rows[case] = dict(
                case=case, protein=pdb, pdb=protein, dx=grid, status=status, reason=reason
            )
        return rows

    def stage(self, row, folder):
        """Stream and verify just the selected PDB and DX. Never read ligand files."""
        paths, hashes = {}, {}
        for label in ("pdb", "dx"):
            key = row[label]
            target = folder / Path(key).name
            h = hashlib.sha256()
            with self.open(key) as source, target.open("xb") as out:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    h.update(chunk)
                    out.write(chunk)
            hashes[label] = h.hexdigest()
            if self.zipped and self.hashes.get(key) != hashes[label]:
                raise ValueError(f"Archive checksum failed for {key}")
            paths[label] = target
        return paths, hashes
