# VoxelProt data

The repository includes everything needed for both smoke tests.

| File | Purpose |
| --- | --- |
| `smoke_test.zip` | Two synthetic examples for training and validation |
| `1EZQ_A.zip` | Protein PDB and DX grid for the detection smoke test |
| `ResNet_5_0.pth` | Pretrained model for detection |

Run these commands from the repository root.

```bash
python -m VoxelProt train --smoke-test
python -m VoxelProt detect --smoke-test
```

For full experiments, put the [Zenodo downloads](../../README.md#datasets) in this folder. Keep the ZIPs compressed with their original filenames. Training also accepts `dataset.zip` as the name of the MaSIF archive. Keep only one copy.
