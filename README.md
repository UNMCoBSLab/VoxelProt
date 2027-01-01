# VoxelProt

VoxelProt trains a ResNet to identify cofactor-binding sites on protein surfaces. One command generates surface features, builds octrees, trains the model and validates it.

[Directory layout](#directory-layout) · [Install](#1-install-dependencies) · [Smoke test](#2-test-the-installation) · [Train](#3-train-on-masif) · [Results](#4-find-your-model-and-results)

## Directory layout

Run all commands from the **repository root**, where `README.md` and `requirements.txt` are located. Put the training ZIP inside the **inner** `VoxelProt/dataset/` folder. The pipeline creates `VoxelProt/outputs/` automatically.

```text
VoxelProt/                         # Repository root
├── README.md
├── requirements.txt
└── VoxelProt/                     # Python package
    ├── __main__.py                # Command-line entry point
    ├── pipeline.py                # Coordinates preparation and training
    ├── data_bundle.py             # Reads the dataset and fold splits
    ├── preparation.py             # Prepares each protein
    ├── dataset/
    │   ├── README.md
    │   ├── smoke_test.zip         # Included in the repository
    │   └── dataset.zip            # Download from Zenodo for full training
    ├── surfaceGeneration/         # Surface points and features
    ├── surface2Octree/            # Positive and negative octrees
    ├── trainModel/                # ResNet training and validation
    └── outputs/                   # Generated files
        ├── smoke_tests/
        ├── preparation/
        └── training/
```

## 1. Install dependencies

Use Linux, Python 3.10 or later and a C++ compiler for [PyKeOps](https://www.kernel-operations.io/keops/python/installation.html). GPU runs also require a compatible NVIDIA driver and CUDA toolkit.

The CUDA smoke test used an NVIDIA RTX A5000 with PyTorch 2.6.0 and CUDA 12.4. To create a Python 3.11 environment for this setup, run the commands below. For other CUDA versions, use the matching [PyTorch installation command](https://pytorch.org/get-started/locally/).

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.cuda.is_available())"
```

The last command should print `True` for GPU training. If you already have a working PyTorch environment, activate it and run `python -m pip install -r requirements.txt`.

## 2. Test the installation

You can run this check before downloading MaSIF.

```bash
python -m VoxelProt train --smoke-test
```

The [bundled smoke test](VoxelProt/dataset/README.md) uses two synthetic examples with prepared features. It skips surface generation, builds octrees, trains for one epoch and runs validation. Look for `Final checkpoint` in the log and the saved model under `VoxelProt/outputs/smoke_tests/`. Use these scores only to check the installation.

To run on CPU, use `python -m VoxelProt train --smoke-test --device cpu`.

## 3. Train on MaSIF

1. Open the [VoxelProt dataset on Zenodo](https://doi.org/10.5281/zenodo.25850457) and download `VoxelProt_MaSIF.zip` (43.304 GB).
2. Save it as `VoxelProt/dataset/dataset.zip`. **Keep it compressed.** You can also keep the original filename in that folder. Only one copy is needed.
3. Check free disk space, then run the command below. Generated features and octrees can take more space than the download.

```bash
python -m VoxelProt train
```

The archive contains protein and ligand structures, electrostatic grids (DX files) and fold splits. By default, VoxelProt prepares fold 0, trains a new model for one epoch on CUDA with seed 42 and validates it. To train for ten epochs, use `python -m VoxelProt train --epochs 10`.

## 4. Find your model and results

Open the path printed after `Working directory`. Each run gets a new `fold_<number>_<timestamp>/` folder.

| Command | Default location |
| --- | --- |
| `python -m VoxelProt train` | `VoxelProt/outputs/training/` |
| `python -m VoxelProt train --smoke-test` | `VoxelProt/outputs/smoke_tests/` |
| `python -m VoxelProt prepare` | `VoxelProt/outputs/preparation/` |

For fold 0, the main outputs are organized as follows.

```text
VoxelProt/outputs/training/fold_0_<timestamp>/
├── prepared/
│   ├── features/                  # Surface feature CSVs
│   ├── BS_octree_cg/              # Positive octrees
│   ├── nonBS_octree_cg/           # Negative octrees
│   ├── dataset/                   # Protein list and active fold splits
│   ├── completed/                 # Per-protein completion records
│   ├── config.json                # Preparation settings
│   └── preparation.csv            # Point counts, tree counts and timings
└── training_<timestamp>/
    ├── ResNet_0_0.pth             # First checkpoint for fold 0
    ├── metrics.csv                # Validation accuracy and time per epoch
    └── run.json                   # Run settings and final checkpoint name
```

Checkpoints follow `ResNet_<epoch>_<fold>.pth`, starting at epoch 0. The log ends with the paths to `metrics.csv` and the final checkpoint. The `prepare` command stops after creating `prepared/`.

<details>
<summary>Test surface generation, use another drive or resume training</summary>

To test surface generation on one training protein and one validation protein, supply the full archive explicitly. Adjust the filename if needed.

```bash
python -m VoxelProt train --smoke-test --data VoxelProt/dataset/dataset.zip
```

To keep data and results on a larger drive, choose a new or empty working directory.

```bash
python -m VoxelProt train --data /mnt/data/VoxelProt_MaSIF.zip --work-dir /mnt/results/fold0
```

To resume, use the same data, fold, seed and device. Reuse only a trusted local run.

- **Reuse prepared files** by adding `--work-dir /path/to/previous/run --reuse`. Point to the folder containing `prepared/`. Training starts with a fresh model.
- **Continue from a checkpoint** by also adding `--checkpoint /path/to/model.pth`. Training resumes at the next epoch and writes to a new `training_<timestamp>/` folder.

</details>

## Citation

If you use VoxelProt in your research, please cite the following paper.

```bibtex
@inproceedings{liang2026voxel,
  author    = {Liang, Jingbo and Jacobson, Bruna},
  title     = {Voxel-Based Deep Learning Method for Local Detection of Protein-Ligand Binding Sites},
  booktitle = {Proceedings of the 17th ACM International Conference on Bioinformatics, Computational Biology and Health Informatics},
  pages     = {1--10},
  year      = {2026}
}
```

## License

The VoxelProt source code is released under the MIT License. Each dataset is subject to the license and attribution requirements stated in its own release.

## Data attribution

If you use the MaSIF training data, please also cite the [MaSIF paper](https://doi.org/10.1038/s41592-019-0666-6).

Jingbo Liang preprocessed the MaSIF-ligand data for VoxelProt by separating protein and ligand structures and preparing the matching electrostatic grids.
