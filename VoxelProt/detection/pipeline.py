"""Detect COACH420 or HOLO4K pockets from protein PDBs and DX grids on CUDA."""

from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import os
import shlex
import sys
import tempfile
import time
import traceback
from collections import Counter
from datetime import datetime
from pathlib import Path
from zipfile import BadZipFile, ZipFile

from .inputs import Inputs

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parent
DATASET = PACKAGE / "dataset"
OUTPUTS = PACKAGE / "outputs"
REFERENCE_SHA256 = "170aeaf78c9b78a334ed3b6675c63877c91125dbdb080c9f805b56ca628638af"
LAYOUT = ("surfaceNormals", "KH", "electro_info", "candidates", "atomtype", "shape_index3")
COLUMNS = (
    "protein",
    "case",
    "status",
    "surface_points",
    "clusters",
    "downsampled",
    "visited",
    "views",
    "phase1",
    "phase2",
    "cutoff1",
    "cutoff2",
    "surface_s",
    "read_s",
    "preparation_s",
    "search_s",
    "detection_s",
    "write_s",
    "reason",
)


def stamp():
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def sha_bytes(content):
    return hashlib.sha256(content).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_load(p):
    return json.loads(p.read_text(encoding="utf8"))


def json_save(p, obj):
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(p)


def write_table(p, fields, records):
    tmp = p.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(records)
    tmp.replace(p)


def code_digest():
    shared = PACKAGE / "surface2Octree"
    files = sorted(ROOT.glob("*.py")) + [shared / "dictionary.py", shared / "shufflekeytable.py"]
    files.extend(sorted((PACKAGE / "surfaceGeneration").glob("*.py")))
    checks = {}
    for path in files:
        checks[str(path.relative_to(PACKAGE))] = sha_file(path)
    if "surfaceGeneration/SASFeature2CSV.py" not in checks:
        raise FileNotFoundError("Install this detector alongside the VoxelProt training pipeline.")
    return sha_bytes(json.dumps(checks, sort_keys=True).encode())


def file_index(folder):
    return {
        str(p.relative_to(folder)): sha_file(p) for p in sorted(folder.rglob("*")) if p.is_file()
    }


def check_saved(root, case, raw, signature):
    result = root / "predictions" / (case + "_out")
    marker = root / "details" / case / "result.json"
    if not marker.is_file():
        return None
    state = json_load(marker)
    if (
        state.get("case") != case
        or state.get("signature") != signature
        or state["input_sha256"] != raw
    ):
        raise ValueError(
            "A completed case has different inputs or settings. Choose a new --work-dir folder."
        )
    if not state.get("files") or state["files"] != file_index(result):
        raise ValueError(
            "A completed pocket file changed. Choose a new --work-dir folder to protect it."
        )
    if sha_file(marker.parent / "points.csv") != state["points_sha256"]:
        raise ValueError("A completed points.csv changed. Choose a new --work-dir folder.")
    if "features" in state and file_index(marker.parent / "features") != state["features"]:
        raise ValueError("Saved features changed. Choose a new --work-dir folder.")
    return state


def generate_features(pdb, grid, folder, device):
    """Call the training surface generator once and retain its original table ordering."""
    from VoxelProt.surfaceGeneration.SASFeature2CSV import SESfea2CSV
    from .infer import seed_all

    seed_all(42)
    SESfea2CSV(pdb.name, pdb, folder, grid, device=device)
    paths = [folder / table / (pdb.name + ".csv") for table in LAYOUT]
    for table, path in zip(LAYOUT, paths):
        if not path.is_file() or (table != "candidates" and not path.stat().st_size):
            raise ValueError(f"Surface generation did not produce a usable {table} table")
    return paths


def predict(engine, inputs, root, item, signature, keep_features):
    case = item["case"]
    final = root / "predictions" / (case + "_out")
    details = root / "details" / case
    with tempfile.TemporaryDirectory(prefix=f".work_{case}_", dir=root) as tmp:
        stage = Path(tmp)
        paths, hashes = inputs.stage(item, stage)
        saved = check_saved(root, case, hashes, signature)
        if saved is not None:
            return saved["metrics"], "verified"
        if final.exists() or details.exists():
            backup = root / "incomplete" / (case + "_" + stamp())
            backup.mkdir(parents=True)
            for previous in (final, details):
                if previous.exists():
                    previous.rename(backup / previous.name)

        start = time.perf_counter()
        print("  Generating surface and features from PDB + DX", flush=True)
        tables = generate_features(paths["pdb"], paths["dx"], stage / "features", engine.device)
        elapsed = time.perf_counter() - start
        print(f"  Surface and features {elapsed:.2f} s. Running batched detection.", flush=True)
        metrics = engine.detect([paths["pdb"], *tables], case, stage)
        metrics["surface_s"] = elapsed
        pocket_dir = stage / final.name
        files = file_index(pocket_dir)
        if len(files) != metrics["phase2"] + 1:
            raise RuntimeError("Unexpected final file count")
        info = stage / "details"
        info.mkdir()
        (stage / "points.csv").rename(info / "points.csv")
        state = {
            "case": case,
            "protein": item["protein"],
            "signature": signature,
            "input_sha256": hashes,
            "files": files,
            "metrics": metrics,
            "points_sha256": sha_file(info / "points.csv"),
        }
        if keep_features:
            (stage / "features").rename(info / "features")
            state["features"] = file_index(info / "features")
        json_save(info / "result.json", state)
        pocket_dir.rename(final)
        info.rename(details)
    return metrics, "done"


def setup_cache(output_parent):
    root = output_parent / ".voxelprot_cache"
    for var, name in (
        ("KEOPS_CACHE_FOLDER", "keops"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("TORCH_HOME", "torch"),
        ("XDG_CACHE_HOME", "xdg"),
        ("TMPDIR", "tmp"),
        ("TORCH_EXTENSIONS_DIR", "extensions"),
        ("TRITON_CACHE_DIR", "triton"),
        ("MPLCONFIGDIR", "mpl"),
    ):
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault(var, str(directory))


def execute(args, inputs, plan, signature, config, weights):
    root = args.out
    if (
        root.exists()
        and (not args.resume or not (root / "run.json").exists())
        and any(p.name != ".lock" for p in root.iterdir())
    ):
        raise ValueError(
            "Output folder already contains unrelated files. Use --resume for a matching run or choose an empty --work-dir folder."
        )
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process is using this output folder.") from exc
        if (root / "run.json").exists() and json_load(root / "run.json").get(
            "signature"
        ) != signature:
            raise ValueError(
                "Existing run settings do not match. Use the same settings to resume or a new --work-dir folder."
            )
        setup_cache(root.parent)
        from .infer import Detector

        engine = Detector(weights, args.gpu, 4, 42)
        from VoxelProt.surfaceGeneration.SASFeature2CSV import SESfea2CSV  # noqa: F401
        import pykeops
        from . import detection_helper as helper
        import numpy as np

        # Record the actual arithmetic used by the unmodified energy function.
        grid = str(helper.split_cube(np.zeros(3, dtype=np.float32)).dtype)
        engine.environment["energy_grid"] = grid
        engine.environment["pykeops"] = str(pykeops.__version__)
        print(f"Energy grid {grid}. 4 points per batch, 10 views, seed 42.")
        if grid != "float64":
            print(
                "NumPy 1.26.4 produced a float64 energy grid in testing. Other versions may affect rankings."
            )
        if (root / "run.json").exists() and json_load(root / "run.json").get(
            "environment"
        ) != engine.environment:
            raise ValueError(
                "The CUDA device or software versions changed. Choose a new --work-dir folder."
            )
        if not (root / "run.json").exists():
            json_save(
                root / "run.json",
                {
                    "signature": signature,
                    "configuration": config,
                    "checkpoint": str(args.checkpoint),
                    "environment": engine.environment,
                    "created": stamp(),
                },
            )
        for d in ("predictions", "details", "errors"):
            (root / d).mkdir(exist_ok=True)
        print(f"Output {root}\nCheckpoint SHA-256 {config['checkpoint_sha256']}", flush=True)
        resume_cmd = [sys.executable, "-u", "-m", "VoxelProt", "detect", "--resume", str(root)]
        print("Resume with", shlex.join(resume_cmd), flush=True)
        write_table(
            root / "inputs.csv", ("case", "protein", "pdb", "dx", "status", "reason"), plan.values()
        )
        start = time.perf_counter()

        def save_progress():
            write_table(root / "summary.csv", COLUMNS, plan.values())
            counts = Counter(row["status"] for row in plan.values())
            done = counts["done"] + counts["verified"]
            eligible = len(plan) - counts["skipped_no_dx"]
            json_save(
                root / "progress.json",
                {
                    "listed": len(plan),
                    "finished": done,
                    "eligible": eligible,
                    "status": dict(counts),
                    "all_eligible_complete": done == eligible and done > 0,
                    "invocation_s": time.perf_counter() - start,
                    "total_surface_s": sum(row.get("surface_s", 0) for row in plan.values()),
                    "total_detection_s": sum(row.get("detection_s", 0) for row in plan.values()),
                },
            )
            return done, eligible

        save_progress()
        for i, row in enumerate(plan.values(), 1):
            label = f"[{i}/{len(plan)}] {row['protein']}"
            if row["status"] != "pending":
                print(label, row["status"], row["reason"], flush=True)
                continue
            print(label, flush=True)
            try:
                metrics, status = predict(engine, inputs, root, row, signature, args.keep_features)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}"
                row.update(status="failed", reason=reason)
                (root / "errors" / f"{row['case']}_{stamp()}.txt").write_text(
                    traceback.format_exc(), encoding="utf8"
                )
                print("  FAILED", reason, flush=True)
                engine.cleanup()
            else:
                row.update(metrics, status=status)
                print(
                    f"  {status}   {row['visited']} points   {row['phase2']} pockets   "
                    f"detection {row['detection_s']:.2f} s",
                    flush=True,
                )
            save_progress()
        done, eligible = save_progress()
        print("Summary", root / "summary.csv")
        print("Predictions", root / "predictions")
        print(
            f"Completed {done}/{eligible} eligible proteins. Skipped for DX {len(plan) - eligible}."
        )
        if done != eligible or not done:
            print("INCOMPLETE. See summary.csv and errors/.")
            return 2
        return 0


def arguments(argv):
    p = argparse.ArgumentParser(prog="python -m VoxelProt detect", description=__doc__)
    p.add_argument(
        "--dataset", type=str.upper, choices=("COACH420", "HOLO4K"), help="Default COACH420"
    )
    p.add_argument("--split", choices=("excluded", "all"), help="Default excluded")
    p.add_argument(
        "--data",
        type=Path,
        help="Directory of Zenodo ZIPs or extracted dataset (default VoxelProt/dataset)",
    )
    p.add_argument(
        "--checkpoint",
        type=Path,
        help="Trusted checkpoint (default VoxelProt/dataset/ResNet_5_0.pth)",
    )
    p.add_argument("--gpu", type=int, help="Visible CUDA device index (default 0)")
    p.add_argument(
        "--keep-features",
        action="store_true",
        help="Keep newly generated CSVs under details/<ID>/features",
    )
    sample = p.add_mutually_exclusive_group()
    sample.add_argument(
        "--only", type=str.upper, metavar="ID", help="One listed protein, e.g. 1EZQ_A or 11BG"
    )
    sample.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use local VoxelProt/dataset/1EZQ_A.zip or test 11BG with local HOLO4K data",
    )
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run",
        "--check-only",
        action="store_true",
        help="Check list, file sizes and checkpoint hash without CUDA",
    )
    mode.add_argument(
        "--work-dir", "--out", type=Path, dest="out", help="New or empty output directory"
    )
    mode.add_argument(
        "--resume", type=Path, metavar="RUN", help="Verify completed predictions and continue a run"
    )
    args = p.parse_args(argv)
    if args.gpu is not None and args.gpu < 0:
        p.error("Choose a non-negative GPU index")
    if args.resume and (
        args.smoke_test
        or args.keep_features
        or any(
            x is not None
            for x in (args.dataset, args.data, args.checkpoint, args.split, args.only, args.gpu)
        )
    ):
        p.error("--resume reads settings from the selected detection run")
    for name in ("out", "resume", "data", "checkpoint"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    return args


class LocalSmokeInputs(Inputs):
    """Use the same planner and staging code with a single local COACH420 pair."""

    dataset = "COACH420"
    cases = {"1EZQ_A": "prot_1ezqA.pdb"}
    release = "local-1EZQ_A"
    list_hash = sha_bytes(b"prot_1ezqA.pdb\n")
    hashes = {
        "COACH420/split_proteins/prot_1ezqA.pdb": "d7c3f4e81ab2990fd082964a0c10cfd46e8b5bcd5ed5e730c094acf03a99b892",
        "COACH420/dx_outputs/prot_1ezqA.pqr.dx": "1db8c8745a3766c629a09c6aa4f2786cfaa50f29a947695e980e5d7d9cc82941",
    }

    def __init__(self, source, split):
        self.source = source
        self.root = source.parent
        self.split = split
        self.zipped = source.name == "1EZQ_A.zip"

    def __enter__(self):
        self.archive = ZipFile(self.source) if self.zipped else None
        return self

    def __exit__(self, *exc):
        if self.archive is not None:
            self.archive.close()

    def size(self, key):
        name = Path(key).name
        if self.archive is None:
            path = self.root / name
            return path.stat().st_size if path.is_file() else -1
        if self.archive.namelist().count(name) > 1:
            raise ValueError(f"Duplicate smoke-test file {name}")
        return self.archive.getinfo(name).file_size if name in self.archive.namelist() else -1

    def open(self, key):
        name = Path(key).name
        if self.archive is None:
            return (self.root / name).open("rb")
        return self.archive.open(name)

    def verify(self):
        for key, expected in self.hashes.items():
            check = hashlib.sha256()
            with self.open(key) as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    check.update(block)
            if check.hexdigest() != expected:
                raise ValueError(
                    f"The local 1EZQ_A test file differs from the reference: {Path(key).name}"
                )
        print("Verified the local 1EZQ_A PDB and DX grid.", flush=True)


def open_inputs(args):
    if args.dataset == "COACH420" and args.only == "1EZQ_A":
        names = ("1EZQ_A.zip", "prot_1ezqA.pdb")
        if args.smoke_test and args.data.is_dir():
            for name in names:
                if (args.data / name).is_file():
                    args.data = args.data / name
                    break
        # Also reopen a saved local sample for --resume, without switching sources.
        if args.data.name in names:
            return LocalSmokeInputs(args.data, args.split)
    return Inputs(args.data, args.dataset, args.split)


def run(args):
    if args.resume:
        args.out = args.resume
        prior = json_load(args.resume / "run.json")
        cfg = prior["configuration"]
        args.dataset, args.split = cfg["dataset"], cfg["split"]
        args.gpu, args.only = cfg["gpu_index"], cfg["only"]
        args.data = Path(cfg["source"])
        args.checkpoint = Path(prior["checkpoint"])
        args.keep_features = cfg["keep_features"]
    else:
        args.dataset = args.dataset or "COACH420"
        args.split = args.split or "excluded"
        args.data = args.data or DATASET.resolve()
        args.checkpoint = args.checkpoint or (DATASET / "ResNet_5_0.pth").resolve()
        args.gpu = args.gpu if args.gpu is not None else 0
        if args.smoke_test:
            args.only = "1EZQ_A" if args.dataset == "COACH420" else "11BG"
            print(
                "One-protein installation check using a real input. Do not report this as a benchmark."
            )
        stem = f"{args.dataset.lower()}_{args.split}"
        if args.only:
            stem += "_" + args.only
        args.out = args.out or (OUTPUTS / "detection" / f"{stem}_{stamp()}").resolve()

    with open_inputs(args) as inputs:
        plan = inputs.plan(args.only)
        if isinstance(inputs, LocalSmokeInputs) and plan["1EZQ_A"]["status"] == "pending":
            inputs.verify()
        if not args.dry_run and (
            args.out.is_relative_to(inputs.root)
            or inputs.root.is_relative_to(args.out)
            or args.checkpoint.is_relative_to(args.out)
        ):
            raise ValueError("Use separate input and output directories.")
        counts = Counter(row["status"] for row in plan.values())
        print(
            f"{args.dataset} {args.split}   {len(plan)} listed   {counts['pending']} ready   "
            f"{counts['skipped_no_dx']} skipped for DX   {counts['missing']} missing PDBs"
        )
        print(
            "Data",
            args.data if isinstance(inputs, LocalSmokeInputs) else inputs.root,
            "(ZIP)" if inputs.zipped else "(extracted)",
        )
        for row in (r for r in plan.values() if r["status"] != "pending"):
            print(row["case"], row["reason"])
        if not counts["pending"]:
            print("No eligible proteins. No inference performed.")
            return 2
        if not args.checkpoint.is_file() or not args.checkpoint.stat().st_size:
            raise FileNotFoundError(
                f"Missing checkpoint {args.checkpoint}. Use --checkpoint to select a trained model."
            )
        weights = args.checkpoint.read_bytes()
        weights_hash = sha_bytes(weights)
        if weights_hash != REFERENCE_SHA256:
            print("Checkpoint differs from the reference ResNet_5_0.pth. Predictions may differ.")
        cfg_now = {
            "source": str(args.data),
            "zipped": inputs.zipped,
            "release": inputs.release,
            "dataset": args.dataset,
            "split": args.split,
            "list_sha256": inputs.list_hash,
            "checkpoint_sha256": weights_hash,
            "code_sha256": code_digest(),
            "only": args.only,
            "seed": 42,
            "batch_size": 4,
            "gpu_index": args.gpu,
            "keep_features": args.keep_features,
        }
        signature = sha_bytes(json.dumps(cfg_now, sort_keys=True).encode())
        if args.resume and (prior.get("signature") != signature or cfg != cfg_now):
            raise ValueError("Inputs, settings, code or checkpoint differ from the previous run.")
        if args.dry_run:
            print("Checkpoint SHA-256", weights_hash)
            print(
                "Plan: generate fresh surfaces and features from PDB + DX, then run batched detection on CUDA."
            )
            print("Input check complete. No model loading or CUDA inference.")
            return 2 if counts["missing"] else 0
        print("Working directory", args.out, flush=True)
        return execute(args, inputs, plan, signature, cfg_now, weights)


def main(argv=None):
    try:
        return run(arguments(argv))
    except KeyboardInterrupt:
        print(
            "Interrupted. To continue a saved run, use --resume and its working directory.",
            file=sys.stderr,
        )
        return 130
    except (OSError, ValueError, RuntimeError, ImportError, KeyError, TypeError, BadZipFile) as exc:
        print(f"STOPPED. {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
