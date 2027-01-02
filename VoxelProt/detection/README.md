# Pocket detection

After [installation](../../README.md#install), run these commands from the repository root. The first checks the bundled input and checkpoint. The second predicts pockets on CUDA using `1EZQ_A.zip` and `ResNet_5_0.pth` from `VoxelProt/dataset/`.

```bash
python -m VoxelProt detect --smoke-test --dry-run
python -m VoxelProt detect --smoke-test
```

For a full experiment, [download the benchmark files](../../README.md#datasets) and [choose a dataset and split](../../README.md#detect-pockets). The `all` split includes the proteins in `excluded`.

## Results

Open the run folder printed under `VoxelProt/outputs/detection/`.

| File | Contents |
| --- | --- |
| `summary.csv` | Status, runtime and pocket count for each protein |
| `predictions/1EZQ_A_out/pocket/pocket1.pdb` | Highest-ranked pocket for 1EZQ_A |
| `predictions/1EZQ_A_out/1EZQ_A_info.txt` | Pocket ranks, energies and atom counts |

Use `python -m VoxelProt detect --help` for more options.
