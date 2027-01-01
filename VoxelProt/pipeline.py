"""Run VoxelProt from local inputs or a packaged MaSIF data ZIP."""
from __future__ import annotations

import argparse
import os
import sys
import time
import zipfile
from dataclasses import replace
from datetime import datetime
from pathlib import Path

from .data_bundle import LIST, canonical, digest_file, names_text, read_inputs, split_name
from .preparation import NEG, POS, prepare, save_json, seed_all

PACKAGE = Path(__file__).resolve().parent
DATASET = PACKAGE / "dataset"
OUTPUTS = PACKAGE / "outputs"
SMOKE_DATA = DATASET / "smoke_test.zip"


def default_data(smoke_test):
    """Resolve packaged inputs relative to this module, independent of the shell."""
    if smoke_test:
        return SMOKE_DATA
    archive = DATASET / "dataset.zip"
    original = DATASET / "VoxelProt_MaSIF.zip"
    return original if original.is_file() and not archive.exists() else archive


def run_directory(args):
    """Give each purpose, fold and invocation its own destination."""
    if args.work_dir is not None:
        return args.work_dir.expanduser().resolve()
    if getattr(args, "smoke_test", False):
        purpose = "smoke_tests"
    elif args.command == "prepare":
        purpose = "preparation"
    else:
        purpose = "training"
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    return OUTPUTS / purpose / f"fold_{args.fold}_{stamp}"


def arguments(argv=None):
    p = argparse.ArgumentParser(prog="python -m VoxelProt", description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("--data", type=Path,
                        help="ZIP or local MaSIF folder (default VoxelProt/dataset/dataset.zip, "
                             "also accepts VoxelProt_MaSIF.zip in that folder)")
    source.add_argument("--dataset-dir", type=Path,
                        help="Local folder containing cross_val_splits and the protein list")
    source.add_argument("--dx-dir", type=Path, help="Override the local grid directory")
    source.add_argument("--features", type=Path,
                        help="Use five precomputed feature folders instead of DX")
    source.add_argument("--fold", type=int, help="Fold number. Default 0 for training, all for check")
    run = argparse.ArgumentParser(add_help=False, parents=[source])
    run.add_argument("--device", choices=("cuda", "cpu"), default="cuda",
                     help="Compute device (default cuda)")
    run.add_argument("--seed", type=int, default=42, help="Base seed (default 42)")
    run.add_argument("--work-dir", type=Path,
                     help="Override the run folder under VoxelProt/outputs/ or select one for --reuse")
    run.add_argument("--reuse", action="store_true",
                     help="Verify and reuse preprocessing in a trusted local --work-dir")
    run.add_argument("--dry-run", action="store_true",
                     help="Check file headers and split membership, print the plan, then stop")
    train = commands.add_parser("train", parents=[run],
                                help="Prepare inputs, train ResNet and validate each epoch")
    train.add_argument("--epochs", type=int, default=1, help="Additional epochs to run (default 1)")
    train.add_argument("--smoke-test", action="store_true",
                       help="Use the bundled synthetic examples, or add --data to test the first "
                            "training and validation entries of your own dataset")
    train.add_argument("--checkpoint", type=Path,
                       help="Restore model and Adam and begin at the next epoch index")
    train.add_argument("--validation-mode", default="legacy", choices=("legacy", "eval"),
                       help="legacy retains active BatchNorm during validation (default)")
    commands.add_parser("prepare", parents=[run], help="Stop once features and octrees are ready")
    commands.add_parser("check", parents=[source], help="Verify the data and any manifest checksums")
    args = p.parse_args(argv)
    if args.data is None:
        args.data = default_data(getattr(args, "smoke_test", False))
    if args.fold is not None and args.fold < 0:
        p.error("Use a nonnegative --fold.")
    if args.command in ("train", "prepare"):
        args.fold = 0 if args.fold is None else args.fold
        if not 0 <= args.seed < 2**32:
            p.error("Use an unsigned 32-bit --seed.")
        if args.reuse and not args.work_dir:
            p.error("--reuse requires a trusted --work-dir from a previous run.")
    if args.command == "train" and args.epochs < 1:
        p.error("Use a positive --epochs count.")
    return args


def configure(work, device):
    # Keep generated data and caches outside the input tree.
    cache_root = OUTPUTS if OUTPUTS in work.parents else work.parent
    cache = cache_root / ".voxelprot_cache"
    for key, leaf in (("KEOPS_CACHE_FOLDER", "keops"), ("TMPDIR", "tmp"),
                      ("CUDA_CACHE_PATH", "cuda"), ("TORCH_HOME", "torch"),
                      ("XDG_CACHE_HOME", "xdg"), ("TORCH_EXTENSIONS_DIR", "extensions"),
                      ("TRITON_CACHE_DIR", "triton"), ("MPLCONFIGDIR", "mpl")):
        if key not in os.environ:
            target = cache / leaf
            target.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(target)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    sys.dont_write_bytecode = True
    import torch
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use the CUDA environment or explicitly select --device cpu.")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print("PyTorch", torch.__version__, torch.cuda.get_device_name() if device == "cuda" else "CPU")


def verify(inputs):
    """Check every selected file against the manifest if one was supplied."""
    if inputs.checksums:
        for index, (key, path) in enumerate(inputs.paths.items(), start=1):
            if digest_file(path) != inputs.checksums[key]:
                raise ValueError(f"Input checksum mismatch for {key}")
            if index % 100 == 0:
                print(f"  Checked {index}/{len(inputs.paths)} input files", flush=True)
        print("All selected input checksums match.")
    print("PASS. Checked file pairing, PDB records, input headers and fold membership.")


def check_work(work, reuse):
    """Keep all preparation files together. Accept older flat runs on explicit reuse."""
    prepared = work / "prepared"
    if reuse:
        if (work / "config.json").is_file() and not (prepared / "config.json").is_file():
            return work
        if not (prepared / "config.json").is_file():
            raise FileNotFoundError(f"No previous preparation at {work}")
    elif work.exists() and (not work.is_dir() or any(work.iterdir())):
        raise FileExistsError(f"Choose a new --work-dir. The path is in use: {work}")
    return prepared


def resume_check(training, checkpoint):
    """Fail on an incompatible state before committing time to preprocessing."""
    import torch

    probe = training.ResNet()
    optimizer = torch.optim.Adam(probe.parameters())
    try:
        _, _, start = training.load_checkpoint(checkpoint, probe, optimizer, "cpu")
    except Exception as exc:
        raise ValueError(f"Incompatible ResNet/Adam checkpoint {checkpoint}. {exc}") from exc
    print(f"Checkpoint verified. Will continue at epoch index {start}.")


def fit(training, args, work, prepared, counts, prep_seconds):
    import torch

    seed_all(args.seed, args.device)
    t0 = time.perf_counter()
    output = training.train_model(
        "ResNet", args.epochs, args.fold, prepared / POS, prepared / NEG,
        lr=0.001, candidate_number=11, checkpoint_path=args.checkpoint,
        device=args.device, dataset_dir=prepared / "dataset", output_dir=work,
        validation_mode=args.validation_mode, additional=True,
    )
    elapsed = time.perf_counter() - t0
    files = list(output.glob("ResNet_*.pth"))
    if len(files) != args.epochs:
        raise RuntimeError("Missing a saved training checkpoint.")
    last = max(files, key=lambda p: int(p.stem.split("_")[1]))
    save_json(output / "run.json", {
        "smoke_test": args.smoke_test,
        "final_checkpoint": last.name, "model": "ResNet", "fold": args.fold,
        "epochs": args.epochs, "validation_mode": args.validation_mode, "seed": args.seed,
        "device": args.device, "torch": str(torch.__version__), "counts": counts,
        "preparation_seconds": prep_seconds, "training_and_validation_seconds": elapsed,
        "initial_checkpoint_sha256": digest_file(args.checkpoint) if args.checkpoint else None,
    })
    print("Validation metrics", output / "metrics.csv")
    print(f"Training and validation took {elapsed:.2f} s. Final checkpoint", last, flush=True)


def smoke_subset(inputs, fold):
    """Keep one train ID and one validation ID, preserving their source order and seeds."""
    selected = {role: inputs.folds[fold][role][:1] for role in ("train", "val")}
    active = {items[0] for items in selected.values()}
    stems = [name for name in inputs.stems if name in active]
    metadata = {"dataset/" + LIST: names_text(stems)}
    for role, items in selected.items():
        metadata["dataset/" + split_name(fold, role)] = names_text(items)
    paths = {key: inputs.paths[key] for s in stems for key in canonical(s, inputs.ready)}
    checksums = {k: inputs.checksums[k] for k in paths} if inputs.checksums else {}
    return replace(inputs, stems=stems, folds={fold: selected}, metadata=metadata,
                   paths=paths, checksums=checksums,
                   positions={s: inputs.positions[s] for s in stems})


def execute(inputs, args):
    selected = inputs.selected(args.fold)
    if args.seed + max(inputs.positions.values()) >= 2**32:
        raise ValueError("The last protein seed exceeds the NumPy seed range.")
    work = run_directory(args)
    prepared = check_work(work, args.reuse)
    train = args.command == "train"
    if train and args.checkpoint:
        args.checkpoint = args.checkpoint.expanduser().resolve()
        if not args.checkpoint.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")
    print(f"Plan for fold {args.fold} on {args.device} with seed {args.seed}")
    action = "Read five prepared tables" if inputs.ready else "Generate seven surface tables"
    print(f"  {action} for {len(selected)} training and validation proteins.")
    print("  Build positive and negative octrees with ten views per box. Exclude test proteins.")
    if train:
        print(f"  Train ResNet for {args.epochs} additional epoch(s). "
              f"Validation mode {args.validation_mode}.")
    if args.dry_run:
        print("Output location", work)
        print("PASS. Checked headers and splits. No CUDA, model or full checksum check. No outputs written.")
        return

    print("Working directory", work, flush=True)
    prepared.mkdir(parents=True, exist_ok=args.reuse)
    configure(work, args.device)
    # Load every required stage up front. Keep check and dry-run free of ML imports.
    if not inputs.ready:
        from .surfaceGeneration.SASFeature2CSV import SESfea2CSV  # noqa: F401
    from .surface2Octree.negativeOctree import surface2negativeOctree  # noqa: F401
    from .surface2Octree.positiveOctree import surface2postiveOctree  # noqa: F401
    if train:
        from .trainModel import train_model_helper as training
        if args.checkpoint:
            resume_check(training, args.checkpoint)
        else:
            print("Fresh ResNet training from epoch index 0.")
    started = time.perf_counter()
    counts = prepare(inputs, selected, args, prepared)
    elapsed = time.perf_counter() - started
    print(f"Preparation took {elapsed:.2f} s. Report", prepared / "preparation.csv", flush=True)
    if train:
        fit(training, args, work, prepared, counts, elapsed)


def main(argv=None):
    args = arguments(argv)
    try:
        print("Input", args.data.expanduser().resolve(), flush=True)
        with read_inputs(args.data, args.dataset_dir, args.dx_dir, args.fold,
                         include_test=args.command == "check",
                         features=args.features) as inputs:
            if inputs.smoke_only and args.command != "check" and not getattr(args, "smoke_test", False):
                raise ValueError("The synthetic dataset is reserved for train --smoke-test. "
                                 "Use the full MaSIF download for normal preparation or training.")
            if args.command == "train" and args.smoke_test:
                if inputs.smoke_only:
                    print("Synthetic inputs with prepared features. Surface generation is skipped.")
                inputs = smoke_subset(inputs, args.fold)
                split = inputs.folds[args.fold]
                print(f"SMOKE TEST only. Train {split['train'][0]}, validate {split['val'][0]}. "
                      "Do not use these scores for reporting.")
            inputs.describe()
            if args.command == "check":
                verify(inputs)
            else:
                execute(inputs, args)
        return 0
    except KeyboardInterrupt:
        if args.command in ("prepare", "train"):
            print("Stopped. To reuse completed inputs, supply the printed --work-dir and --reuse. "
                  "Use --checkpoint separately to continue saved weights.", file=sys.stderr)
        return 130
    except (OSError, ValueError, ImportError, RuntimeError, zipfile.BadZipFile) as exc:
        print(f"ERROR. {exc}", file=sys.stderr)
        if exc.__cause__ and str(exc.__cause__) not in str(exc):
            print(f"Reason: {exc.__cause__}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

