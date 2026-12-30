# VoxelProt

VoxelProt is a deep learning framework for detecting protein–ligand
binding sites using octree-based sparse voxel representations.
It integrates geometric and chemical features of protein surfaces
to identify potential ligand-binding regions.

## Quick Start

A pretrained model and example protein features are provided
in the `example/` directory.

After installing the required dependencies, run the following
command from the repository root:

```bash
python -m example.detection_example
```

## Dependencies
### Python Packages

- PyTorch
- NumPy
- SciPy
- PyKeOps
- scikit-learn
- Biopython
- tqdm
- NetworkX
- Matplotlib
- GridDataFormats

### External Tools

- [Reduce](https://github.com/rlabduke/reduce) — Hydrogen atom preparation.
- [APBS](https://server.poissonboltzmann.org/) — Electrostatic potential calculation.

### Hardware Requirements

The provided detection example is configured to use a CUDA-enabled GPU.

## Repository Structure

| Directory | Description |
|-----------|-------------|
| [dataset](VoxelProt/dataset/) | Dataset information and preprocessing |
| [surfaceGeneration](VoxelProt/surfaceGeneration/) | Protein surface generation and feature extraction |
| [surface2Octree](VoxelProt/surface2Octree/) | Sparse voxel representation and octree construction |
| [trainModel](VoxelProt/trainModel/) | Neural network architectures and training |
| [detection](VoxelProt/detection/) | Binding site prediction |
| [evaluation](VoxelProt/evaluation/) | Performance evaluation and benchmark comparisons |
| [example](example/) | Pretrained model and demonstration files |

## Example Output

The provided example uses the pretrained model
`example/ResNet_5_0.pth` and the example protein 1BXM.

After successful execution, predicted binding sites are saved under
`example/voxelprot_output/`.

## Experimental Workflow

The following scripts correspond to the main stages of the
VoxelProt workflow. Update dataset and output paths in the scripts
to match your local environment before running them.

| Step | Task | Script |
|------|------|--------|
| 1 | Protein preprocessing | [preprocess.py](VoxelProt/dataset/preprocess.py) |
| 2 | Surface generation and feature extraction | [SASGeneration_runner.py](VoxelProt/surfaceGeneration/SASGeneration_runner.py) |
| 3 | Octree construction | [octree_generation_runner.py](VoxelProt/surface2Octree/octree_generation_runner.py) |
| 4 | Model training | [train_model_runner.py](VoxelProt/trainModel/train_model_runner.py) |
| 5 | Binding site detection | [detection_runner.py](VoxelProt/detection/detection_runner.py) |
| 6 | Ground-truth extraction | [get_true_binding_site_runner.py](VoxelProt/evaluation/get_true_binding_site_runner.py) |
| 7 | Performance evaluation | [voxel_eval_runner.py](VoxelProt/evaluation/voxel_eval_runner.py) |

## Benchmark Comparisons

VoxelProt was evaluated against the following binding site
prediction methods. Install and run each method separately
before executing its corresponding evaluation script.

| Method | Evaluation Script |
|--------|-------------------|
| Fpocket | [fpocket_runner.py](VoxelProt/evaluation/fpocket_runner.py) |
| P2Rank | [prank_runner.py](VoxelProt/evaluation/prank_runner.py) |
| DeepSurf | [deepsurf_runner.py](VoxelProt/evaluation/deepsurf_runner.py) |
| Kalasanty | [kalasanty_runner.py](VoxelProt/evaluation/kalasanty_runner.py) |

## Citation

If you use VoxelProt in your research, please cite our paper.

Jingbo Liang and Bruna Jacobson. 2026.
**Voxel-Based Deep Learning Method for Local Detection of
Protein-Ligand Binding Sites.**
17th ACM International Conference on Bioinformatics,
Computational Biology and Health Informatics (ACM BCB 2026).

[https://doi.org/10.1145/3807503.3819493](https://doi.org/10.1145/3807503.3819493)

## License

This project is distributed under the [MIT License](LICENSE).
