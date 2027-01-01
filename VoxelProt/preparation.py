"""Prepare complete VoxelProt training and validation samples, one protein at a time."""
from __future__ import annotations

import csv
import hashlib
import json
import os
import random
import shutil
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from .data_bundle import TABLES, digest_file

POS = "BS_octree_cg"
NEG = "nonBS_octree_cg"
ALL_TABLES = TABLES + ("shape_index", "shape_index3")


def save_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)


def seed_all(seed, device):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)


def check_features(features, pid, tables):
    import numpy as np
    rows = None
    for table, width in zip(tables, (6, 2, 1, 1, 10, 1, 1)):
        path = features / table / f"{pid}.csv"
        if not path.is_file() or not path.stat().st_size:
            if table == "candidates":
                raise ValueError(f"{pid} has no candidate indices for negative generation. "
                                 "Check the input and the original preprocessing settings.")
            raise ValueError(f"Missing or empty feature table {path}")
        matrix = np.loadtxt(path, delimiter=",", ndmin=2)
        if matrix.shape[1] != width or not np.isfinite(matrix).all():
            raise ValueError(f"Unexpected dimensions or nonfinite values in {path}")
        if table == "candidates":
            if (matrix < 0).any() or (matrix >= rows).any() or (matrix != np.floor(matrix)).any():
                raise ValueError(f"Invalid surface indices in {path}")
        elif rows is None:
            rows = len(matrix)
        elif rows != len(matrix):
            raise ValueError(f"Mismatched surface row count in {path}")
    return rows


def build(stem, files, stage, device, seed, ready):
    from .surface2Octree.positiveOctree import surface2postiveOctree
    from .surface2Octree.negativeOctree import surface2negativeOctree
    pid = stem[:4]
    protein, ligand, *sources = files
    features = stage / "features"
    positive, negative = stage / POS, stage / NEG
    positive.mkdir()
    negative.mkdir()
    if ready:
        print("  Using prepared surface tables", flush=True)
        for table, source in zip(TABLES, sources):
            (features / table).mkdir(parents=True)
            shutil.copyfile(source, features / table / f"{pid}.csv")
    else:
        from .surfaceGeneration.SASFeature2CSV import SESfea2CSV
        print("  Surface and seven feature tables", flush=True)
        seed_all(seed, device)
        SESfea2CSV(pid, protein, features, sources[0], device=device)
    rows = check_features(features, pid, TABLES if ready else ALL_TABLES)
    tables = [str(features / name / f"{pid}.csv") for name in TABLES]
    print(f"  {rows} surface points. Generating all positive and negative views.", flush=True)
    fixed = (pid, 4, protein, ligand)
    seed_all(seed, device)
    surface2postiveOctree(*fixed, *tables, str(positive) + os.sep,
                         device=device, data_type="masif_data")
    seed_all(seed, device)
    surface2negativeOctree(*fixed, 11, *tables, str(negative) + os.sep,
                           device=device, data_type="masif_data")
    return rows


def group_info(files, pid, role):
    """Check all ten views before a group can be passed to the archived validator."""
    groups = defaultdict(set)
    h = hashlib.sha256()
    for path in sorted(files):
        tag = path.stem[len(pid):]
        if path.is_symlink() or not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Invalid local tree file {path}")
        if not path.name.startswith(pid) or not tag.isdigit() or len(tag) < (2 if role == POS else 3):
            raise ValueError(f"Unexpected octree name {path}")
        index = tag[:-1] if role == POS else tag[:-2]
        if int(index) >= (1500 if role == POS else 11):
            raise ValueError(f"Octree {path.name} exceeds the original validation index range.")
        groups[tag[:-1]].add(tag[-1])
        h.update(f"{path.name} {path.stat().st_size}\n".encode())
    if any(v != set("0123456789") for v in groups.values()):
        raise ValueError(f"Incomplete ten-view group for {pid} in {role}")
    return {"count": len(files), "file_index": h.hexdigest()}


def prepare(inputs, selected, args, work):
    """Build all views for one fold and save a completion marker for each protein."""
    # Each completed case gets a marker only after all files have been committed.
    # Existing pickles are read solely on explicit reuse of a trusted local run.
    cfg = {"format": 1, "seed": args.seed, "device": args.device, "fold": args.fold,
           "stems": selected, "ready_features": inputs.ready, "splits": inputs.folds[args.fold],
           "positions": inputs.positions}
    if getattr(args, "smoke_test", False):
        cfg["smoke_test"] = True
    cfg_file = work / "config.json"
    if args.reuse:
        if not cfg_file.is_file() or json.loads(cfg_file.read_text()) != cfg:
            raise ValueError("Work directory belongs to another split, device or seed. Use a fresh directory.")
    else:
        save_json(cfg_file, cfg)
    for path in (work / "completed", work / POS, work / NEG, work / "tmp"):
        path.mkdir(exist_ok=True)
    for name, payload in inputs.metadata.items():
        path = work / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists() and path.read_bytes() != payload:
            raise ValueError(f"Metadata mismatch in {path}")
        if not path.exists():
            path.write_bytes(payload)

    previous = defaultdict(list)
    ids = {stem[:4] for stem in selected}
    if args.reuse:
        for role in (POS, NEG):
            for file in (work / role).glob("*.pkl"):
                if file.name[:4] not in ids:
                    raise ValueError(f"Unexpected cached tree {file}. Use a fresh work directory.")
                previous[(file.name[:4], role)].append(file)
    records = []
    # Include completed files in the report even after a restart.
    started = time.perf_counter()
    for number, stem in enumerate(selected):
        pid, seed = stem[:4], args.seed + inputs.positions[stem]
        print(f"[{number+1}/{len(selected)}] {stem}    seed {seed}", flush=True)
        marker = work / "completed" / f"{stem}.json"
        t0 = time.perf_counter()
        with inputs.materialize(stem, work / "tmp") as (paths, digests):
            if marker.exists():
                info = json.loads(marker.read_text())
                if (info.get("stem"), info.get("seed")) != (stem, seed):
                    raise ValueError(f"Wrong preprocessing marker for {stem}. Use a fresh work directory.")
                if set(info.get("features", {})) != set(TABLES if inputs.ready else ALL_TABLES):
                    raise ValueError(f"Incomplete feature index for {stem}. Use a fresh work directory.")
                if info["input_sha256"] != digests:
                    raise ValueError(f"Input data changed for {stem}. Use a fresh work directory.")
                for role in (POS, NEG):
                    actual = group_info(previous.pop((pid, role), []), pid, role)
                    if actual != info[role]:
                        raise ValueError(f"Cached tree list changed for {stem}. Use a fresh work directory.")
                for name, sha in info["features"].items():
                    if digest_file(work / "features" / name / f"{pid}.csv") != sha:
                        raise ValueError(f"Cached feature data changed for {stem}.")
                print("  Reusing prepared inputs")
            else:
                info = {"stem": stem, "seed": seed, "input_sha256": digests}
                with tempfile.TemporaryDirectory(dir=work / "tmp") as folder:
                    stage = Path(folder)
                    try:
                        info["surface_points"] = build(stem, paths, stage, args.device, seed, inputs.ready)
                    except Exception as exc:
                        raise RuntimeError(f"Could not prepare {stem}. {exc}") from exc
                    for role in (POS, NEG):
                        trees = list((stage / role).glob("*.pkl"))
                        info[role] = group_info(trees, pid, role)
                        if previous[(pid, role)] and not (
                                {p.name for p in previous[(pid, role)]} <= {p.name for p in trees}):
                            raise ValueError(f"Unrecognized old outputs for {stem}. Choose a new --work-dir.")
                    if not info[POS]["count"]:
                        raise ValueError(f"{stem} has no positive boxes. Check the paired ligand and coordinate frame.")
                    info["features"] = {}
                    for name in (TABLES if inputs.ready else ALL_TABLES):
                        path = stage / "features" / name / f"{pid}.csv"
                        dest = work / "features" / name / path.name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        info["features"][name] = digest_file(path)
                        path.replace(dest)
                    for role in (POS, NEG):
                        for path in list((stage / role).glob("*.pkl")):
                            path.replace(work / role / path.name)
                info["prep_seconds"] = time.perf_counter() - t0
                save_json(marker, info)
        print(f"  {info[POS]['count']} positive trees, {info[NEG]['count']} negative trees", flush=True)
        records.append(info)
        done = number + 1
        if done == 1 or done % 10 == 0 or done == len(selected):
            elapsed = time.perf_counter() - started
            free = shutil.disk_usage(work).free / 2**30
            print(f"  Prepared {done}/{len(selected)} in {elapsed / 60:.1f} min. "
                  f"Free space on output drive {free:.1f} GiB.", flush=True)
    for role, members in inputs.folds[args.fold].items():
        if role == "test":
            continue
        names = set(members)
        for label in (POS, NEG):
            if not sum(r[label]["count"] for r in records if r["stem"] in names):
                raise ValueError(f"No {label} trees for the {role} split. Training stopped.")
    report = work / "preparation.csv"
    temporary = report.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["protein", "seed", "surface_points", "positive_trees", "negative_trees", "prep_s"])
        for r in records:
            writer.writerow([r["stem"], r["seed"], r["surface_points"], r[POS]["count"],
                             r[NEG]["count"], r["prep_seconds"]])
    temporary.replace(report)
    return {
        "proteins": len(records),
        "positive_trees": sum(row[POS]["count"] for row in records),
        "negative_trees": sum(row[NEG]["count"] for row in records),
    }
