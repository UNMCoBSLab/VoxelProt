"""Read VoxelProt MaSIF inputs without importing the ML stack."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .surface2Octree.dictionary import COFACTOR, k

VERSION = "voxelprot-masif-v1"
LIST = "pdb_list_experiments.csv"
SPLITS = "cross_val_splits"
ROLES = ("train", "val", "test")
TABLES = ("surfaceNormals", "KH", "electro_info", "candidates", "atomtype")
MAX_META = 16 * 1024**2


def digest_file(path):
    with path.open("rb") as src:
        return transfer(src)[0]


def transfer(src, dst=None):
    """Stream large DX grids instead of holding them in RAM."""
    digest = hashlib.sha256()
    count = 0
    for chunk in iter(lambda: src.read(1024 * 1024), b""):
        if dst is not None:
            dst.write(chunk)
        digest.update(chunk)
        count += len(chunk)
    return digest.hexdigest(), count


def text_file(path, expected=None):
    with path.open("rb") as f:
        data = f.read(MAX_META + 1)
    if len(data) > MAX_META:
        raise ValueError(f"Unexpectedly large metadata file {path}")
    if expected and hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"Metadata checksum mismatch for {path}")
    return data.decode("utf-8-sig")


def identifier(text, source):
    token = text.strip().removeprefix("prot_").removesuffix(".pdb")
    if not re.fullmatch(r"[A-Za-z0-9]{4}(?:_[A-Za-z0-9]+)?", token):
        raise ValueError(f"Unexpected protein identifier {text!r} in {source}. Use ID or ID_CHAIN.")
    return token


def split_name(fold, role):
    return f"{SPLITS}/fold_{fold}/{role}.txt"


def canonical(stem, ready):
    paired = (f"split_proteins/prot_{stem}.pdb", f"split_ligands/lig_{stem}.pdb")
    if ready:
        return paired + tuple(f"features/{key}/{stem[:4]}.csv" for key in TABLES)
    return paired + (f"dx_outputs/prot_{stem}.pqr.dx",)


def names_text(items):
    return ("\n".join(items) + "\n").encode("ascii")


def first_atom(path, allowed):
    with path.open("rb") as f:
        for line in f:
            if line[:6] in (b"ATOM  ", b"HETATM") and len(line) >= 54:
                if line[17:20].decode("ascii", errors="ignore").strip() in allowed:
                    return
    raise ValueError(f"No recognized atoms in {path}")


def check_grid(path):
    with path.open("rb") as f:
        buf = f.read(65536)
    if not re.search(rb"class\s+gridpositions\s+counts\s+\d+\s+\d+\s+\d+", buf, re.I):
        raise ValueError(f"Missing OpenDX grid header in {path}")


def size_of(path):
    if isinstance(path, zipfile.Path):
        return path.root.getinfo(path.at).file_size
    return path.stat().st_size


@dataclass
class Inputs:
    stems: list
    folds: dict
    paths: dict
    checksums: dict
    metadata: dict
    zipped: bool
    ready: bool
    positions: dict
    smoke_only: bool = False

    def describe(self):
        print("Input mode", "prepared features" if self.ready else "protein, ligand and DX")
        for n, parts in self.folds.items():
            counts = ", ".join(f"{role} {len(ids)}" for role, ids in parts.items())
            print(f"Fold {n}   {counts}")
        size = sum(size_of(p) for p in self.paths.values())
        print(f"{len(self.stems)} unique protein IDs. {len(self.paths)} paired input files. "
              f"{size / 1024**2:,.2f} MiB before compression.")

    def selected(self, number):
        fold = self.folds[number]
        active = set(fold["train"] + fold["val"])
        return [s for s in self.stems if s in active]

    @contextmanager
    def materialize(self, stem, tmp):
        """Read one matched set of inputs from a ZIP. Never extract arbitrary archive paths."""
        with tempfile.TemporaryDirectory(dir=tmp) as folder:
            local = []
            digests = []
            for key in canonical(stem, self.ready):
                path = self.paths[key]
                if self.zipped:
                    dest = Path(folder) / key
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("rb") as src, dest.open("xb") as dst:
                        sha, _ = transfer(src, dst)
                    path = dest
                else:
                    sha = digest_file(path)
                if self.checksums and sha != self.checksums[key]:
                    raise ValueError(f"Input checksum mismatch for {key}")
                local.append(str(path))
                digests.append(sha)
            yield local, digests


def local_roots(data, dataset_dir, dx_dir, features):
    root = data
    if data.name in ("split_proteins", "split_ligands"):
        root = data.parent
    if data.name == "dx_outputs":
        dx_dir = dx_dir or data
        root = data.parent if (data.parent / "split_proteins").is_dir() else data.parent / "masif"
    if not (root / "split_proteins").is_dir() and (root / "masif/split_proteins").is_dir():
        root = root / "masif"
    for name in ("split_proteins", "split_ligands"):
        if not (root / name).is_dir():
            raise FileNotFoundError(f"Expected {root / name}. Supply the MaSIF root with --data.")
    candidates = ([dataset_dir] if dataset_dir else [
        root / "dataset", root, Path(__file__).resolve().parent / "dataset",
        Path.cwd() / "VoxelProt/dataset", Path.home() / "VoxelProt/dataset",
    ])
    dataset = next((d for d in candidates if (d / SPLITS).is_dir()), None)
    if dataset is None:
        raise FileNotFoundError("Supply --dataset-dir containing cross_val_splits/fold_0/train.txt "
                                "and val.txt. No random splits will be generated.")
    grids = [dx_dir] if dx_dir else [root / "dx_outputs", root.parent / "dx_outputs"]
    grids = list(dict.fromkeys(d.resolve() for d in grids if d.is_dir()))
    print("Data", root, "\nSplit metadata", dataset)
    return root, dataset, grids, features


@contextmanager
def read_inputs(data, dataset_dir=None, dx_dir=None, fold=None, include_test=True, features=None):
    if features and dx_dir:
        raise ValueError("Choose either --features or --dx-dir.")
    source = data.expanduser().resolve()
    if not source.exists():
        if source.name == "smoke_test.zip":
            raise FileNotFoundError(f"Missing smoke test archive: {source}. Restore the bundled file "
                                    "or pass --data with the full MaSIF archive.")
        raise FileNotFoundError(f"Input does not exist: {source}. Put the full MaSIF training ZIP in "
                                "VoxelProt/dataset/ as dataset.zip or VoxelProt_MaSIF.zip, or pass "
                                "--data with its path. To try the bundled sample, run "
                                "python -m VoxelProt train --smoke-test.")
    if source.is_file():
        if dataset_dir or dx_dir or features:
            raise ValueError("Use the ZIP's own inputs, or pass an unpacked directory.")
        with zipfile.ZipFile(source) as z:
            if len(z.namelist()) != len(set(z.namelist())):
                raise ValueError("Duplicate paths in the input archive.")
            root = zipfile.Path(z, "masif/")
            yield collect(root, root / "dataset", [root / "dx_outputs"], None, fold, include_test)
    else:
        roots = local_roots(source, dataset_dir.expanduser().resolve() if dataset_dir else None,
                            dx_dir.expanduser().resolve() if dx_dir else None,
                            features.expanduser().resolve() if features else None)
        yield collect(*roots, fold, include_test)


def collect(root, dataset, grids, features, fold, include_test):
    zipped = isinstance(root, zipfile.Path)
    sha = {}
    smoke_only = False
    manifest = root / "manifest.json"
    if manifest.is_file():
        record = json.loads(text_file(manifest))
        if not isinstance(record, dict) or record.get("format") != VERSION:
            raise ValueError("Unexpected data manifest format.")
        smoke_only = record.get("purpose") == "synthetic-smoke-test"
        if features is not None:
            raise ValueError("A packaged directory uses the inputs recorded in its manifest.")
        if record.get("mode", "dx") == "features":
            features = root / "features"
        sha = record.get("sha256")
        if (not isinstance(sha, dict) or not sha or
                not all(isinstance(v, str) and re.fullmatch("[0-9a-f]{64}", v) for v in sha.values())):
            raise ValueError("Missing input checksums.")
    if zipped and not sha:
        raise ValueError("Missing masif/manifest.json. Training needs the full VoxelProt_MaSIF.zip "
                         "download with structures, grids and split lists. A ZIP containing only "
                         "metadata and a checkpoint cannot train the model.")

    if features is None and not grids:
        raise FileNotFoundError("Supply --dx-dir with the original .pqr.dx grids, or --features.")
    if features is not None and not features.is_dir():
        raise FileNotFoundError(f"Missing feature directory {features}")

    def metadata(name):
        key = f"dataset/{name}"
        if sha and key not in sha:
            raise ValueError(f"Missing checksum for {key}")
        return text_file(dataset / name, sha.get(key))

    mapping = {}
    if (dataset / LIST).is_file():
        rows = csv.reader(io.StringIO(metadata(LIST)))
        tokens = [r[0].strip() for r in rows if r and r[0].strip()]
        if tokens and tokens[0].lower() in {"id", "pdb", "pdb_id", "pdbid", "pdb_chain", "pdb_id_chain"}:
            tokens.pop(0)
    else:
        if sha:
            raise FileNotFoundError(f"Missing {dataset / LIST}")
        print("No protein list found. Resolving explicit split IDs from the PDB filenames.")
        tokens = sorted(p.name for p in (root / "split_proteins").iterdir()
                        if re.fullmatch(r"prot_[A-Za-z0-9]{4}_[A-Za-z0-9]+\.pdb", p.name))
    for value in tokens:
        stem = identifier(value, LIST)
        if "_" not in stem:
            raise ValueError(f"Expected ID_CHAIN in {LIST}, found {value!r}")
        pid = stem[:4].upper()
        mapping.setdefault(pid, [])
        if stem not in mapping[pid]:
            mapping[pid].append(stem)

    available = sorted(int(p.name[5:]) for p in (dataset / SPLITS).iterdir()
                       if p.is_dir() and re.fullmatch(r"fold_(0|[1-9][0-9]*)", p.name))
    wanted = available if fold is None else [fold]
    if not wanted or not set(wanted).issubset(available):
        raise FileNotFoundError(f"Requested fold {fold}. Available folds in {dataset / SPLITS}: {available}")
    folds, chosen = {}, {}
    for n in wanted:
        seen, parts = {}, {}
        for role in ROLES:
            name = split_name(n, role)
            if role == "test" and not (dataset / name).is_file():
                continue
            if not (dataset / name).is_file():
                raise FileNotFoundError(f"Missing required split {dataset / name}")
            values = []
            for line in metadata(name).splitlines():
                if not line.strip():
                    continue
                tag = identifier(line, name)
                pid = tag[:4].upper()
                if pid in seen:
                    raise ValueError(f"Fold {n} repeats {pid} in {seen[pid]} and {role}. "
                                     "Each four-character ID must belong to exactly one split per fold.")
                seen[pid] = role
                if role == "test" and not include_test:
                    continue
                options = mapping.get(pid, [])
                if "_" in tag:
                    options = [v for v in options if v == tag or
                               (v[:4].upper() == pid and v[5:] == tag[5:])]
                if len(options) != 1:
                    raise ValueError(f"{name} contains {tag}. Expected one matching ID_CHAIN in {LIST}, "
                                     f"found {options}. Resolve missing or ambiguous chains before training.")
                stem = options[0]
                if chosen.setdefault(pid, stem) != stem:
                    raise ValueError(f"Conflicting chains for {pid}. The octree filenames use ID only.")
                values.append(stem)
            if not values and role != "test":
                raise ValueError(f"No entries in {name}")
            if values:
                parts[role] = values
        folds[n] = parts
    stems = [chosen[pid] for pid in mapping if pid in chosen]
    meta = {"dataset/" + LIST: names_text(stems)}
    for n, parts in folds.items():
        for role, values in parts.items():
            meta["dataset/" + split_name(n, role)] = names_text(values)

    paths, errors = {}, []
    for stem in stems:
        p, l, *rest = canonical(stem, features is not None)
        try:
            files = [(p, root / p), (l, root / l)]
            if features is not None:
                files.extend((key, features / key.split("/", 1)[1]) for key in rest)
            else:
                dx = [g / name for g in grids for name in (f"prot_{stem}.pqr.dx", f"prot_{stem}.dx")
                      if (g / name).is_file()]
                if not dx:
                    raise FileNotFoundError(f"Missing {Path(rest[0]).name} in the DX folder(s)")
                if len(dx) != 1 and not (not zipped and all(dx[0].samefile(v) for v in dx[1:])):
                    raise ValueError(f"Multiple grids match {stem}. Select one with --dx-dir.")
                files.append((rest[0], dx[0]))
            for key, path in files:
                if not path.is_file() or not size_of(path):
                    raise FileNotFoundError(f"Missing or empty file {path}")
                if sha and key not in sha:
                    raise ValueError(f"Missing manifest entry {key}")
                paths[key] = path
            first_atom(paths[p], k)
            first_atom(paths[l], COFACTOR)
            if features is None:
                check_grid(paths[rest[0]])
            else:
                for key, width in zip(rest, (6, 2, 1, 1, 10)):
                    with paths[key].open("rb") as f:
                        row = f.readline(4096).strip().split(b",")
                    if len(row) != width:
                        raise ValueError(f"Expected {width} columns in {key}")
                    for value in row:
                        float(value)
        except (OSError, ValueError) as exc:
            errors.append(f"{stem} — {exc}")
    if errors:
        raise ValueError(f"{len(errors)} incomplete or invalid protein sets. First issues\n"
                         + "\n".join(errors[:12]))
    # Keep the seed per source-list position even when a held-out ID is skipped.
    positions = {pid: index for index, pid in enumerate(mapping)}
    if sha and "positions" in record:
        order = record["positions"]
        if (not isinstance(order, dict) or any(type(order.get(s)) is not int or order[s] < 0
                                                for s in stems)):
            raise ValueError("Invalid input seed positions in manifest.")
        order = {stem: order[stem] for stem in stems}
    else:
        order = {stem: positions[stem[:4].upper()] for stem in stems}
    if len(set(order.values())) != len(order):
        raise ValueError("Repeated seed positions in manifest.")
    return Inputs(stems, folds, paths, sha, meta, zipped, features is not None, order, smoke_only)
