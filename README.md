# VoxelProt

**VoxelProt-ligand** predicts the location and 3D shape of ligand-binding pockets on proteins. It samples patches of the protein’s solvent-accessible surface and encodes their geometry and chemistry in sparse voxel grids organized as octrees. A 3D convolutional network identifies likely binding regions. A local search then expands around these regions and ranks the resulting pockets using an energy score.

![VoxelProt overview](figures/pipeline.png)

## 1. Install

Run these commands from the repository root. This setup uses Linux, Python 3.11, a C++ compiler and CUDA 12.4.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

For detection with the pretrained model, [go directly to step 5](#5-download-the-model-and-detection-datasets).

## 2. Run a training smoke test

The bundled test uses two synthetic examples. No dataset download is needed.

```bash
python -m VoxelProt train --smoke-test
```

## 3. Train on MaSIF

Download `VoxelProt_MaSIF.zip` (43.3 GB) from [Zenodo](https://doi.org/10.5281/zenodo.25850457). Save it as **`VoxelProt/dataset/dataset.zip`** and keep it compressed.

```bash
python -m VoxelProt train
```

This command generates surface features, builds octrees, trains for one epoch on fold 0 and validates the model. Add `--epochs 10` to train for ten epochs.

## 4. Find your training results

Look for `Working directory` in the log. For fold 0, the main results are organized as shown below.

```text
VoxelProt/outputs/training/fold_0_<timestamp>/
├── prepared/                # Surface features and octrees
└── training_<timestamp>/
    ├── ResNet_0_0.pth       # Model checkpoint
    ├── metrics.csv          # Validation accuracy and timing
    └── run.json             # Run settings
```

Smoke test results go to `VoxelProt/outputs/smoke_tests/`.

## 5. Download the model and detection datasets

Save the pretrained model and the ZIP files in **`VoxelProt/dataset/`**.

1. Check for `VoxelProt/dataset/ResNet_5_0.pth` in your copy of the repository. If it is missing, open [ResNet_5_0.pth](VoxelProt/dataset/ResNet_5_0.pth) and download the raw file.
2. Download the ZIPs for your benchmark from [Zenodo](https://doi.org/10.5281/zenodo.25850457). Keep them compressed with their original filenames. All four experiments together require the six ZIPs below.

| Benchmark | Download files |
| --- | --- |
| COACH420 (7.8 GB) | [VoxelProt_COACH420_part001.zip](https://zenodo.org/records/25850457/files/VoxelProt_COACH420_part001.zip?download=1)<br>[VoxelProt_COACH420_metadata.zip](https://zenodo.org/records/25850457/files/VoxelProt_COACH420_metadata.zip?download=1) |
| HOLO4K (129.5 GB) | [VoxelProt_HOLO4K_part001.zip](https://zenodo.org/records/25850457/files/VoxelProt_HOLO4K_part001.zip?download=1)<br>[VoxelProt_HOLO4K_part002.zip](https://zenodo.org/records/25850457/files/VoxelProt_HOLO4K_part002.zip?download=1)<br>[VoxelProt_HOLO4K_part003.zip](https://zenodo.org/records/25850457/files/VoxelProt_HOLO4K_part003.zip?download=1)<br>[VoxelProt_HOLO4K_metadata.zip](https://zenodo.org/records/25850457/files/VoxelProt_HOLO4K_metadata.zip?download=1) |

## 6. Run detection

From the repository root, you can first test detection on `1EZQ_A` using the COACH420 files and pretrained model.

```bash
python -m VoxelProt detect --smoke-test
```

Choose one command or run the entire block for all four experiments.

```bash
# COACH420 excluded (407 proteins)
python -m VoxelProt detect --dataset COACH420 --split excluded

# COACH420 all (409 proteins)
python -m VoxelProt detect --dataset COACH420 --split all

# HOLO4K excluded (4,306 proteins)
python -m VoxelProt detect --dataset HOLO4K --split excluded

# HOLO4K all (4,315 proteins)
python -m VoxelProt detect --dataset HOLO4K --split all
```

Each run generates surface features from the protein PDB and its DX grid, then predicts and ranks pockets on CUDA. Proteins with missing or empty DX grids are skipped. The `all` split includes every protein in `excluded`. Running both splits processes those proteins twice.

## 7. Find your detection results

The log prints the `Working directory` for each experiment. Results go to `VoxelProt/outputs/detection/<dataset>_<split>_<timestamp>/`. A COACH420 excluded run has this layout.

```text
VoxelProt/outputs/detection/coach420_excluded_<timestamp>/
├── summary.csv                 # Status, timings and pocket counts per protein
├── run.json                    # Model and run settings
├── predictions/1EZQ_A_out/
│   ├── 1EZQ_A_info.txt         # Pocket ranks, energies and atom counts
│   └── pocket/
│       └── pocket1.pdb         # Highest-ranked pocket
└── details/1EZQ_A/points.csv   # Point scores
```

Open `summary.csv` to check which proteins finished, were skipped or failed. For more options, see the [detection guide](VoxelProt/detection/README.md).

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
