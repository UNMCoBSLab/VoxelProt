# VoxelProt

**VoxelProt-ligand** predicts the location and 3D shape of ligand-binding pockets on proteins. It samples patches of the protein’s solvent-accessible surface and encodes their geometry and chemistry in sparse voxel grids organized as octrees. A 3D convolutional network identifies likely binding regions. A local search then expands around these regions and ranks the resulting pockets using an energy score.

![VoxelProt overview](figures/voxelprot.png)

## 1. Install

Run these commands from the repository root. This setup uses Linux, Python 3.11, a C++ compiler and CUDA 12.4.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

## 2. Run a smoke test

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

## 4. Find your results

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
