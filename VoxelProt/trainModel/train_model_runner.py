"""Run from the project root with python -m VoxelProt.trainModel.train_model_runner."""
import argparse
import random
from pathlib import Path

import torch

from .train_model_helper import MODELS, VALIDATION_MODES, train_model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path,
                        help="Directory containing BS_octree_cg and nonBS_octree_cg")
    parser.add_argument("--dataset-dir", type=Path, help="Directory containing cross_val_splits")
    parser.add_argument("--output-dir", type=Path, help="Parent of a new run (default ~/candidate)")
    parser.add_argument("--model", choices=tuple(MODELS), default="ResNet")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=1, help="Number of new epochs to run")
    parser.add_argument("--lr", type=float, default=0.001, help="Fresh Adam learning rate")
    parser.add_argument("--checkpoint", type=Path, help="Resume network and Adam from a .pth file")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--candidates", type=int, default=11)
    parser.add_argument("--validation-mode", choices=VALIDATION_MODES, default="legacy",
                        help="legacy reproduces active BatchNorm, eval freezes running statistics")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.candidates < 1:
        parser.error("Use positive --epochs and --candidates.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment.")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    return train_model(
        args.model, args.epochs, args.fold, args.data / "BS_octree_cg",
        args.data / "nonBS_octree_cg", args.lr, args.candidates,
        args.checkpoint, args.device, dataset_dir=args.dataset_dir,
        output_dir=args.output_dir, validation_mode=args.validation_mode, additional=True,
    )


if __name__ == "__main__":
    main()
