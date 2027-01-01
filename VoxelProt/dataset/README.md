# Training data

Keep this folder beside `pipeline.py` inside the `VoxelProt` package. Run commands from the repository root, one level above the package.

| ZIP in this folder | Purpose |
| --- | --- |
| `smoke_test.zip` | Bundled synthetic installation check. Keep it compressed. |
| `dataset.zip` or `VoxelProt_MaSIF.zip` | Full training archive from [Zenodo](https://zenodo.org/search?q=VoxelProt). Save only one copy. |

## Quick test without a download

```bash
python -m VoxelProt train --smoke-test
```

The test trains on `T001_A` and validates on `T002_B`. These are artificial identifiers. Each example contains a synthetic protein and ligand in PDB format and five prepared feature tables. VoxelProt builds both types of octrees, runs the ResNet and saves results under `VoxelProt/outputs/smoke_tests/`. These scores have no scientific meaning.

## Test the full input pipeline

With the full archive in this folder, use the following command to include surface generation from PDB and DX files.

```bash
python -m VoxelProt train --smoke-test --data VoxelProt/dataset/dataset.zip
```

If you kept the original filename, replace `dataset.zip` in that command with `VoxelProt_MaSIF.zip`. The original fold 0 selects `5JRX_A` for training and `6BC3_A` for validation.

Run `python -m VoxelProt train` for a full fold. Normal training never falls back to the synthetic examples.
