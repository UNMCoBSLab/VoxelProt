"""Generate the seven VoxelProt feature tables for a slice of the MaSIF list."""

import argparse
import os
import sys
from pathlib import Path

DEFAULT_LIST = Path(__file__).resolve().parents[1] / "dataset" / "pdb_list_experiments.csv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data", type=Path, required=True, help="MaSIF directory containing split_proteins/"
    )
    parser.add_argument(
        "--output-dir", type=Path, required=True, help="Write the seven CSV subdirectories here"
    )
    parser.add_argument("--dx-dir", type=Path, help="Directory with matching .pqr.dx grids")
    parser.add_argument(
        "--list-file",
        type=Path,
        default=DEFAULT_LIST,
        help="Default: VoxelProt/dataset/pdb_list_experiments.csv",
    )
    parser.add_argument(
        "--start", type=int, default=0, help="First list position (zero-based, default 0)"
    )
    parser.add_argument(
        "--stop", type=int, default=50, help="Exclusive end of the slice (default 50)"
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, help="First random seed, incremented once per protein")
    parser.add_argument(
        "--all-atoms",
        action="store_true",
        help="Bypass the residue filter for inputs with hydropathy values for every residue",
    )
    parser.add_argument(
        "--allow-existing",
        action="store_true",
        help="Allow a nonempty output directory. Matching CSV files will be replaced.",
    )
    args = parser.parse_args()
    if args.start < 0 or args.stop <= args.start:
        parser.error("Choose 0 <= --start < --stop.")
    if args.seed is not None and not (0 <= args.seed <= 2**32 - (args.stop - args.start)):
        parser.error("The seed for every selected protein must fit in an unsigned 32-bit integer.")
    if not args.list_file.is_file():
        parser.error(f"No list at {args.list_file}. Use --list-file to select one.")
    if not (args.data / "split_proteins").is_dir():
        parser.error(f"Missing directory {args.data / 'split_proteins'}")
    if args.dx_dir is None:
        options = {
            p.resolve()
            for p in (args.data / "dx_outputs", args.data.parent / "dx_outputs")
            if p.is_dir()
        }
        if len(options) != 1:
            parser.error("Use --dx-dir to select the folder containing the .pqr.dx grids.")
        args.dx_dir = options.pop()
    if not args.dx_dir.is_dir():
        parser.error(f"Missing DX directory {args.dx_dir}")
    if args.output_dir.exists():
        if not args.output_dir.is_dir():
            parser.error(f"{args.output_dir} is not a directory.")
        if not args.allow_existing and any(args.output_dir.iterdir()):
            parser.error(
                "Select a new --output-dir or use --allow-existing to permit replacement of matching CSVs."
            )
    return args


def main():
    args = parse_args()
    root = args.output_dir.resolve()
    root.mkdir(parents=True, exist_ok=True)

    # Respect any paths supplied by the caller, including shared cluster caches.
    cache = root.parent / ".voxelprot_cache"
    for key, name in (
        ("KEOPS_CACHE_FOLDER", "keops"),
        ("CUDA_CACHE_PATH", "cuda"),
        ("XDG_CACHE_HOME", "xdg"),
        ("TMPDIR", "tmp"),
        ("TORCH_EXTENSIONS_DIR", "torch"),
    ):
        if key not in os.environ:
            folder = cache / name
            folder.mkdir(parents=True, exist_ok=True)
            os.environ[key] = str(folder)
    sys.dont_write_bytecode = True
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if __package__:
        from .SASFeature2CSV import SESGeneration
    else:
        from SASFeature2CSV import SESGeneration

    print("Writing features under", root, flush=True)
    SESGeneration(
        args.data / "split_proteins",
        root,
        args.dx_dir,
        (args.start, args.stop),
        list_file=args.list_file,
        device=args.device,
        seed=args.seed,
        all_atoms=args.all_atoms,
    )


if __name__ == "__main__":
    main()
