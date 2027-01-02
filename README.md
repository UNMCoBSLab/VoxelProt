# VoxelProt

VoxelProt predicts the location and 3D shape of ligand-binding pockets. It represents the geometry and chemistry of protein surface patches as voxels organized into sparse octrees. A 3D ResNet scores the patches, and a local search builds and ranks pockets.

![VoxelProt pipeline](figures/pipeline.png)

## Install

This setup uses Linux, Conda, a C++ compiler and an NVIDIA GPU with CUDA 12.4.

```bash
git clone https://github.com/UNMCoBSLab/VoxelProt.git
cd VoxelProt
conda create -n voxelprot python=3.11 pip -y
conda activate voxelprot
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt numpy==1.26.4 scipy==1.14.1
```

## Quick check

Run either smoke test from the repository root. Both use the files in `VoxelProt/dataset/` and need no extra downloads.

```bash
# Train and validate on two synthetic examples
python -m VoxelProt train --smoke-test

# Predict pockets for 1EZQ_A using the included ResNet_5_0.pth
python -m VoxelProt detect --smoke-test
```

## Datasets

Download the files for your dataset from [Zenodo](https://doi.org/10.5281/zenodo.25850457). Save the ZIPs in `VoxelProt/dataset/` without renaming or extracting them.

| Experiment | Downloads | Size |
| --- | --- | ---: |
| MaSIF training | [MaSIF](https://zenodo.org/records/25850457/files/VoxelProt_MaSIF.zip?download=1) | 43.3 GB |
| COACH420 detection | [Part 1](https://zenodo.org/records/25850457/files/VoxelProt_COACH420_part001.zip?download=1) · [Metadata](https://zenodo.org/records/25850457/files/VoxelProt_COACH420_metadata.zip?download=1) | 7.8 GB |
| HOLO4K detection | [Part 1](https://zenodo.org/records/25850457/files/VoxelProt_HOLO4K_part001.zip?download=1) · [Part 2](https://zenodo.org/records/25850457/files/VoxelProt_HOLO4K_part002.zip?download=1) · [Part 3](https://zenodo.org/records/25850457/files/VoxelProt_HOLO4K_part003.zip?download=1) · [Metadata](https://zenodo.org/records/25850457/files/VoxelProt_HOLO4K_metadata.zip?download=1) | 129.5 GB |

## Train on MaSIF

The default run trains for one epoch on fold 0 and validates the model.

```bash
python -m VoxelProt train
```

## Detect pockets

Choose one command. The pretrained model uses features generated from each protein PDB and DX grid. VoxelProt skips proteins with missing or empty DX grids.

```bash
python -m VoxelProt detect --dataset COACH420 --split excluded
python -m VoxelProt detect --dataset COACH420 --split all
python -m VoxelProt detect --dataset HOLO4K --split excluded
python -m VoxelProt detect --dataset HOLO4K --split all
```

## Results

Each run prints its working directory under `VoxelProt/outputs/`.

| Folder | What to look for |
| --- | --- |
| `training/` | Model checkpoints (`.pth`) and `metrics.csv` |
| `smoke_tests/` | Training smoke test results |
| `detection/` | `summary.csv` and ranked pocket PDBs in `predictions/`, including the 1EZQ_A smoke test |

## Citation and license

Please cite Liang and Jacobson (2026) when using VoxelProt.

<details>
<summary>BibTeX</summary>

```bibtex
@inproceedings{liang2026voxel,
  author    = {Liang, Jingbo and Jacobson, Bruna},
  title     = {Voxel-Based Deep Learning Method for Local Detection of Protein-Ligand Binding Sites},
  booktitle = {Proceedings of the 17th ACM International Conference on Bioinformatics, Computational Biology and Health Informatics},
  pages     = {1--10},
  year      = {2026}
}
```

</details>

Jingbo Liang preprocessed the MaSIF-ligand data for VoxelProt. If you use these data, please also cite the [MaSIF paper](https://doi.org/10.1038/s41592-019-0666-6).

The code uses the [MIT License](LICENSE). Each dataset has its own license and attribution terms.
