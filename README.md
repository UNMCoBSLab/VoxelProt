# VoxelProt

VoxelProt trains a ResNet to identify binding sites on protein surfaces.

[Training dataset](#1-download-the-training-dataset) · [Installation](#2-install-the-dependencies) · [Train](#3-train-a-new-model) · [Outputs](#4-find-your-model-and-results) · [Resume](#resume-a-run)

## 1. Download the training dataset

[Search Zenodo for the VoxelProt dataset](https://zenodo.org/search?q=VoxelProt)

Download **`VoxelProt_MaSIF.zip`** (43.304 GB).

The expected path is **`data/VoxelProt_MaSIF.zip`**.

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

From the repository root, run

```bash
python -m VoxelProt train
```

VoxelProt reads `data/VoxelProt_MaSIF.zip`, generates surface features and octrees, then trains and validates the ResNet. By default, it trains for **one epoch on fold 0 using CUDA**. Add `--epochs 10` to train for ten epochs.

**Optional quick test** — Run `python -m VoxelProt train --smoke-test` to check your setup with two proteins. Use the full run for research results.

## 4. Find your model and results

Each run creates a folder under `~/candidate/`. The last lines of the training log show the exact paths to these files.

| File | Contents |
| --- | --- |
| `ResNet_0_0.pth` | Model checkpoint for the first epoch of fold 0 |
| `metrics.csv` | Validation accuracy and runtime for each epoch |

Surface features and octrees can take a lot of disk space. To save everything on another drive, add `--work-dir /path/to/new/folder` to the training command.

<a name="resume-a-run"></a>

<details>
<summary>Use another data location or resume a run</summary>

- Add `--data /path/to/VoxelProt_MaSIF.zip` if the ZIP is on another drive.
- To reuse prepared files, add `--work-dir /path/to/previous/run --reuse`.
- To continue training from saved weights, also add `--checkpoint /path/to/model.pth`. Using `--reuse` alone starts a fresh model.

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

The VoxelProt source code is released under the [MIT License](LICENSE). Each dataset is subject to the license and attribution requirements stated in its own release.

## Data attribution

If you use the MaSIF training data, please also cite the [MaSIF paper](https://doi.org/10.1038/s41592-019-0666-6).

Jingbo Liang preprocessed the MaSIF-ligand data for VoxelProt by separating protein and ligand structures and preparing the matching electrostatic grids.
