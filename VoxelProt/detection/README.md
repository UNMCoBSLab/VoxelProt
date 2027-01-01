# Batched pocket detection

VoxelProt generates surface points and features from each protein PDB and its DX grid, builds local octrees and scores ten views per point with the batched ResNet. The two search passes produce ranked pockets. Each new prediction uses fresh features. Reference ligands are reserved for evaluation.

The [pipeline](pipeline.py) connects the training surface generator to the [batched detector](infer.py). The [two search passes](detection_helper.py) use the [detection ResNet](ResNet.py).

## 1. Get the inputs

Use the [training environment](../../README.md) on Linux with CUDA. Download the files for your benchmark from [VoxelProt on Zenodo](https://doi.org/10.5281/zenodo.25850457). Keep the original ZIP files compressed in `VoxelProt/dataset/`.

| Benchmark | Files to download |
| --- | --- |
| COACH420 | `VoxelProt_COACH420_part001.zip` and `VoxelProt_COACH420_metadata.zip` |
| HOLO4K | `VoxelProt_HOLO4K_part001.zip`, `VoxelProt_HOLO4K_part002.zip`, `VoxelProt_HOLO4K_part003.zip` and `VoxelProt_HOLO4K_metadata.zip` |

Place your trained weights at `VoxelProt/dataset/ResNet_5_0.pth`. The dataset ZIPs contain inputs only. To use another compatible checkpoint, pass `--checkpoint /path/to/model.pth`.

## 2. Test one protein

Run from the repository root. The first command checks the COACH420 file list and checkpoint hash. The second generates features and predicts pockets for `1EZQ_A` on CUDA. It needs the COACH420 files and weights.

```bash
python -m VoxelProt detect --dry-run
python -m VoxelProt detect --smoke-test
```

## 3. Run a benchmark

Run either command. The default `excluded` lists contain 407 COACH420 proteins and 4,306 HOLO4K proteins. Add `--split all` for the full list. Proteins with missing or empty DX grids are skipped.

```bash
python -m VoxelProt detect
python -m VoxelProt detect --dataset HOLO4K
```

To keep large downloads on another drive, use `--data /path/to/zip_folder`. The command also accepts an extracted benchmark folder containing `dataset/`, `split_proteins/` and `dx_outputs/`. The split CSV determines the order. Add `--only 3IN1_A` for one COACH420 protein or `--dataset HOLO4K --only 11BG` for one HOLO4K protein.

## 4. Find your results

Each run prints its working directory under `VoxelProt/outputs/detection/`. You can choose another empty folder with `--work-dir`.

| Path inside the run | Contents |
| --- | --- |
| `predictions/1EZQ_A_out/pocket/pocket1.pdb` | Highest-ranked predicted pocket for 1EZQ_A |
| `predictions/1EZQ_A_out/1EZQ_A_info.txt` | Ranks, energies and atom counts |
| `summary.csv` | Per-protein status, timings, pocket count and any skipped inputs |
| `details/1EZQ_A/points.csv` | Point scores for this protein |
| `run.json` | Checkpoint, software versions and run settings |

The detector processes one protein at a time. It removes temporary PDB, DX and feature copies after each protein. Use `--keep-features` to retain the seven newly generated CSVs in `details/<ID>/features/`. To continue an interrupted run, use the printed `--resume` command.

The run uses seed 42 per protein and four points per batch. Detection uses per-octree normalization. The reference CUDA run used PyTorch 2.6.0 with CUDA 12.4, NumPy 1.26.4 and SciPy 1.14.1. Freshly sampled surfaces can give different pockets from archived predictions. Use the same checkpoint, inputs and software versions for comparisons.
