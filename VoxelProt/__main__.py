"""Entry point for VoxelProt training and pocket detection."""

import sys


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if args[:1] == ["detect"]:
        from .detection.pipeline import main as detect

        return detect(args[1:])
    if not args or args[0] in ("-h", "--help"):
        print("usage: python -m VoxelProt {train,prepare,check,detect} [options]")
        print("  train     Prepare MaSIF inputs, train and validate")
        print("  prepare   Prepare MaSIF training samples")
        print("  check     Verify training inputs")
        print("  detect    Predict pockets from protein PDBs and DX grids")
        print("Use a command with --help to see its options.")
        return 0 if args else 2
    from .pipeline import main as training

    return training(args)


if __name__ == "__main__":
    raise SystemExit(main())
