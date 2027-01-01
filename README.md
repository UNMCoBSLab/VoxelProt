# VoxelProt

VoxelProt trains a ResNet to identify cofactor-binding sites on protein surfaces. Run the commands below from the repository root, where `requirements.txt` and this README are located.

[Dataset](#1-download-the-training-dataset) · [Installation](#2-install-the-dependencies) · [Training](#3-train-a-new-model) · [Results](#4-find-your-model-and-results)

## 1. Download the training dataset

**Trying VoxelProt first?** Skip the download and go to [installation](#2-install-the-dependencies). The repository includes a small [smoke test](VoxelProt/dataset/README.md).

For full training, [find the VoxelProt MaSIF dataset on Zenodo](https://zenodo.org/search?q=VoxelProt)https://doi.org/10.5281/zenodo.25850457. Save the complete **43.304 GB** training archive as **`VoxelProt/dataset/dataset.zip`** and keep it compressed. You can also keep the original filename `VoxelProt_MaSIF.zip` in the same folder. Only one copy is needed.

The training archive contains the protein structures, ligands, DX grids and splits. An archive with only lists and model weights cannot be used for training.

## 2. Install the dependencies

Use Linux, Python 3.10 or later, a C++ compiler and a compatible NVIDIA driver and CUDA toolkit for [PyKeOps](https://www.kernel-operations.io/keops/python/installation.html).

The CUDA smoke test used an NVIDIA RTX A5000 and PyTorch 2.6.0 with CUDA 12.4.

For a new Python 3.11 environment with CUDA 12.4, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last value should be `True` for GPU training.

- If you already have a working PyTorch environment, activate it and run only `python -m pip install -r requirements.txt`.
- For a different CUDA version, use the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
- To run on CPU, add `--device cpu`.

## 3. Train a new model

**Optional installation check** with two synthetic examples

```bash
python -m VoxelProt train --smoke-test
```

This checks octree generation, training, validation and checkpoint saving using prepared surface features. It skips surface generation. Use the scores only to check the installation. Add `--device cpu` to run without a GPU.

**Full training** with the MaSIF ZIP

```bash
python -m VoxelProt train
```

VoxelProt generates the surface features and octrees, trains the ResNet for one epoch on fold 0 using CUDA and seed 42, then validates it. Add `--epochs 10` to train for ten epochs. Check disk space first. Generated features and octrees can take more space than the download.

## 4. Find your model and results

Each new run gets its own folder named `fold_<number>_<timestamp>` under `VoxelProt/outputs/`.

| Command | Output folder |
| --- | --- |
| `python -m VoxelProt train` | `VoxelProt/outputs/training/` |
| `python -m VoxelProt train --smoke-test` | `VoxelProt/outputs/smoke_tests/` |
| `python -m VoxelProt prepare` | `VoxelProt/outputs/preparation/` |

Open the folder printed as **Working directory**.

- `prepared/` holds the features, positive and negative octrees, split lists and `preparation.csv`.
- `training_<timestamp>/` holds your model checkpoints, `metrics.csv` and `run.json`. The first checkpoint for fold 0 is `ResNet_0_0.pth`.

The log prints the exact paths to your metrics and final checkpoint. Preparation-only runs stop before training.

<details>
<summary>Use another drive, test raw inputs or resume a run</summary>

- Add `--data /path/to/VoxelProt_MaSIF.zip` to use a different input path.
- To test surface generation too, run `python -m VoxelProt train --smoke-test --data VoxelProt/dataset/dataset.zip`. Use the actual filename if you kept the original. This selects the first training and validation proteins from the chosen fold.
- Add `--work-dir /path/to/new/folder` to choose a different run folder.
- To reuse prepared files, add `--work-dir /path/to/previous/run --reuse` and use the same data, fold, seed and device. Use only your own trusted runs.
- To continue training from a saved model, also add `--checkpoint /path/to/model.pth`. With `--reuse` alone the model starts from scratch.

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
