# VoxelProt

VoxelProt trains a ResNet to identify cofactor-binding sites on protein surfaces. A single command generates surface features, builds octrees, trains the model and validates it after each epoch.

[Training dataset](#1-download-the-training-dataset) · [Installation](#2-install-the-dependencies) · [Train](#3-train-with-one-command) · [Outputs](#4-find-your-model-and-results) · [Resume](#resume-a-run)

## 1. Download the training dataset

[Search Zenodo for the VoxelProt dataset](https://zenodo.org/search?q=VoxelProt)

Look for **VoxelProt Training and Evaluation Dataset for Protein–Cofactor Binding Site Detection**. If the record is missing, publication or indexing may still be in progress.

1. Clone this repository or extract its code ZIP. Open a terminal in the folder containing this README and `requirements.txt`. Run all commands from that folder.
2. Download **`VoxelProt_MaSIF.zip`** (43.304 GB) from the VoxelProt record. **Keep the data ZIP compressed.** The original MaSIF archive has a different layout.
3. Run `mkdir -p data` and put the ZIP in that folder. The expected path is **`data/VoxelProt_MaSIF.zip`**.

Already have the file on another drive? Leave it there and pass its path with `--data`. You only need one copy.

The ZIP contains 1,305 protein IDs, 3,915 input files, split lists and a checksum manifest. Each protein has a protein PDB, a ligand PDB and an OpenDX electrostatic grid. VoxelProt reads one protein at a time.

<details>
<summary>Verify the download on Linux</summary>

Run this from the repository root. The expected result ends in `OK`.

```bash
echo 'b08a64d80581ff3c5a4a2984570ae4d553b8e143fd9193820196702c56c1d2e1  data/VoxelProt_MaSIF.zip' | sha256sum -c -
```

To check every archived input against the manifest, run `python -m VoxelProt check`. This reads the entire dataset, including held-out files.

</details>

## 2. Install the dependencies

Use Linux, Python 3.10 or later, a C++ compiler and a compatible NVIDIA driver and CUDA toolkit for [PyKeOps](https://www.kernel-operations.io/keops/python/installation.html). The CUDA smoke test used an NVIDIA RTX A5000 and PyTorch 2.6.0 with CUDA 12.4.

For a new Python 3.11 environment with CUDA 12.4, run

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

The last value should be `True` for GPU training. If you already have a working PyTorch environment, activate it and run only `python -m pip install -r requirements.txt`. For a different CUDA version, use the [PyTorch installation instructions](https://pytorch.org/get-started/locally/). To run on CPU, add `--device cpu`.

## 3. Train with one command

**Check free disk space first.** A full fold saves CSVs and octrees for 1,044 proteins and can take much more space than the download. Outputs go under `~/candidate/` by default. Use `--work-dir` to choose a new or empty folder on a larger drive.

For a first installation, you can run a short check with `python -m VoxelProt train --smoke-test`. With the supplied fold 0 split it trains on `5JRX_A` and validates on `6BC3_A`. Use this run to check the installation only. Start a separate full run for research results.

For a full fold, run

```bash
python -m VoxelProt train
```

This reads `data/VoxelProt_MaSIF.zip`, prepares fold 0, trains from scratch for **one epoch** on CUDA with seed 42 and runs validation. PyKeOps compiles kernels on first use. Set `--epochs` to the number of epochs you want. Each invocation trains one fold.

To keep the inputs and results on a separate drive, replace the paths in this command with your own.

```bash
python -m VoxelProt train --data /mnt/data/VoxelProt_MaSIF.zip --work-dir /mnt/results/fold0 --fold 0 --epochs 1
```

<details>
<summary>Command options and fold sizes</summary>

| Option | Effect |
| --- | --- |
| `--data /path/to/VoxelProt_MaSIF.zip` | Read the ZIP from another location. |
| `--work-dir runs/fold0` | Put all run outputs in `runs/fold0/` under the current directory. |
| `--fold 1` | Select a different split. Accepted folds in this release are 0 through 5. |
| `--epochs 10` | Run ten epochs, or ten additional epochs when continuing from a checkpoint. |
| `--dry-run` | Check input headers and split membership, print the plan and stop before preparing files or using the GPU. |

| Fold | Training proteins | Validation proteins | Held-out test proteins |
| --- | ---: | ---: | ---: |
| 0 | 940 | 104 | No test list |
| 1–5, each | 783 | 261 | 261 |

The training command excludes held-out test proteins from preparation, training and validation. Test-set evaluation is separate. For all command options, run `python -m VoxelProt train --help`.

</details>

## 4. Find your model and results

Look for **Working directory** near the start of the log. By default, each run gets a new folder under `~/candidate/` in your home directory. Full runs use `pipeline_<timestamp>/` and smoke tests use `pipeline_smoke_<timestamp>/`. If you passed `--work-dir`, that folder is the working directory.

| Path inside the working directory | Contents |
| --- | --- |
| `training_<timestamp>/ResNet_0_0.pth` | First fold 0 checkpoint with model weights, Adam state and epoch index. The pattern is `ResNet_<epoch>_<fold>.pth`, starting at epoch 0. |
| `training_<timestamp>/metrics.csv` | Training tree count, negative and positive box validation accuracies, training time and validation time per epoch. |
| `training_<timestamp>/run.json` | Settings, counts, elapsed times and the final checkpoint filename for a completed run. |
| `preparation.csv` | Seed, surface point count, positive and negative tree counts and preparation time per protein. |
| `features/` | Seven surface CSV tables per protein when starting from DX grids. |
| `BS_octree_cg/` and `nonBS_octree_cg/` | Positive and negative octrees with ten views per box. |
| `config.json`, `dataset/` and `completed/` | Preparation settings, active split lists and per-protein completion records. |

The last lines print the exact paths to the validation metrics and final checkpoint. A shared `.voxelprot_cache/` folder may appear beside the working directory for compiler caches.

## Resume a run

Use the same data, fold, seed, device and code. Reuse only a trusted local working directory because it contains pickled octrees.

- **Interrupted during preparation** — repeat your command with `--work-dir` pointing to the printed working directory and add `--reuse`. Completed proteins are checked and skipped. Incomplete proteins are prepared again.
- **Continue training from saved weights** — also pass `--checkpoint` with the path to a completed `.pth` file from the same fold. Training resumes at the next epoch index and writes to a new `training_<timestamp>/` subfolder. Without `--checkpoint`, `--reuse` starts a fresh model.

## Training details

| Source folder | Role |
| --- | --- |
| [surfaceGeneration](VoxelProt/surfaceGeneration/) | Generate surface points and their geometric and chemical features. |
| [surface2Octree](VoxelProt/surface2Octree/) | Build depth-4 octrees for positive and negative boxes. |
| [trainModel](VoxelProt/trainModel/) | Train a 16-channel ResNet, save checkpoints and validate predictions. |

[The training command](VoxelProt/pipeline.py) reads [input files and splits](VoxelProt/data_bundle.py) and coordinates [per-protein preparation](VoxelProt/preparation.py). The preparation seed is the base seed plus each protein’s position in the input list. Training shuffles the tree list once and makes one Adam update per tree with an initial learning rate of 0.001.

Validation combines ten views by majority vote and counts ties as positive. The default `--validation-mode legacy` keeps BatchNorm active during validation. Use `--validation-mode eval` to freeze its running statistics. Checkpoints are saved before validation. BatchNorm updates and file ordering can make resumed training differ from uninterrupted training.

<details>
<summary>Use prepared local directories instead of the data ZIP</summary>

```bash
python -m VoxelProt train --data /path/to/masif --dataset-dir /path/to/dataset
```

| Path | Required contents |
| --- | --- |
| `masif/split_proteins/` | `prot_<ID_CHAIN>.pdb` |
| `masif/split_ligands/` | `lig_<ID_CHAIN>.pdb` in the same coordinate frame |
| `masif/dx_outputs/` | `prot_<ID_CHAIN>.pqr.dx`. Use `--dx-dir` for a separate grid directory. |
| `dataset/pdb_list_experiments.csv` | Protein IDs with chains in the original seed order |
| `dataset/cross_val_splits/fold_<N>/` | `train.txt`, `val.txt` and optional `test.txt` |

Start with prepared protein and ligand structures. Splitting raw complexes and computing electrostatic grids are separate steps.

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

Jingbo Liang preprocessed the MaSIF-ligand data for VoxelProt by separating protein and ligand structures and preparing the matching electrostatic grids. The [original MaSIF data](https://doi.org/10.5281/zenodo.2625420) were released by Pablo Gainza, Freyr Sverrisson, Federico Monti, Emanuele Rodolà, Michael M. Bronstein and Bruno E. Correia under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
