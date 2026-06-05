# Dense Pose Feature Enhancement for Robust RGB-D 6D Pose Estimation

This repository contains the implementation code for **Dense Pose Feature Enhancement for Robust RGB-D 6D Pose Estimation**.

The project studies RGB-D 6D object pose estimation in cluttered and industrial-style scenes, where occlusion, stacking, dust, illumination changes, and highly similar object texture can make pose regression unstable. Starting from the dense correspondence paradigm used in RDPN6D/GDRN-style methods, this work focuses on improving the PnP regression stage and the rotation supervision strategy.

## Method Overview

The method keeps the dense correspondence-based pose estimation pipeline and refines the feature processing before final pose regression. The main components are:

- **ECA-based pose feature recalibration**: enhances pose-relevant channels before PnP regression and suppresses noisy responses.
- **Residual multi-scale feature enhancement (R-MFE)**: introduces multi-scale spatial context in the PnP head to improve robustness under occlusion, stacking, and weak local texture.
- **Progressive symmetry-aware rotation supervision**: stabilizes rotation learning when object appearance or geometry causes ambiguous orientations.

The goal is to improve pose accuracy while keeping the modification localized to the pose regression stage instead of redesigning the whole dense correspondence pipeline.

## Repository Structure

```text
configs/      Configuration files for different datasets and experiments
core_new/     Main model, training, loss, and data-loading code
lib/          Utility code, rendering/evaluation helpers, and solver utilities
ref/          Dataset metadata definitions
tools/        Dataset preprocessing and evaluation helper scripts
```

Large files and private research materials are intentionally excluded from this repository, including:

- datasets
- training outputs
- checkpoints and pretrained weights
- paper drafts and submission files
- local debug scripts
- compressed archives and large PDFs

## Environment

The code is based on PyTorch and Detectron2-style training utilities. A typical environment should include:

- Python 3.9 or compatible
- PyTorch with CUDA support
- Detectron2
- OpenCV
- NumPy
- SciPy
- mmcv-related utilities if required by the selected configuration

Because CUDA, PyTorch, and Detectron2 versions are tightly coupled, install versions that match your local GPU driver and CUDA toolkit.

## Datasets

The repository expects standard 6D pose estimation datasets to be prepared locally. Datasets are **not** included in this repository.

Commonly used datasets include:

- LineMOD
- Occlusion LineMOD
- YCB-Video

The recommended layout is:

```text
datasets/
  BOP_DATASETS/
    lm/
    lmo/
    ycbv/
```

Generated files such as `xyz_crop`, rendered data, predictions, and evaluation outputs should stay under local dataset or output directories and should not be committed to Git.

## Training and Evaluation

Experiment configurations are placed under `configs/`. The main code is under `core_new/`.

Example configuration locations:

```text
configs/gdrn/lm/
configs/gdrn/lmo/
configs/gdrn/ycbv/
```

Before running experiments, check the dataset paths and output paths in the selected config file. The training and evaluation entry points are in:

```text
core_new/gdrn_modeling/main_gdrn.py
core_new/gdrn_modeling/main_gdrn_onthefly.py
```

The exact command depends on the local environment and configuration file. Keep checkpoints, logs, and generated results under `output/` or `checkpoints/`, which are ignored by Git.

## Reported Results

In the manuscript version associated with this codebase, the method is evaluated on LineMOD, Occlusion LineMOD, and YCB-Video. The reported results include:

- strong ADD(-S) accuracy on LineMOD;
- improved robustness on Occlusion LineMOD;
- competitive ADD-S AUC and ADD(-S) AUC on YCB-Video;
- ablation evidence for channel recalibration, residual multi-scale enhancement, and progressive rotation supervision.

Please refer to the paper for the complete experimental settings, tables, and ablation details.

## Notes

This repository is prepared for code release. It does not include private submission materials, author information, paper PDFs, datasets, checkpoints, or experiment outputs.

If you use or extend this project, please make sure to cite the corresponding paper once the official citation information is available.

## Acknowledgement

This project is developed based on the dense RGB-D 6D pose estimation pipeline used in RDPN6D/GDRN-style methods. We thank the authors of related open-source 6D pose estimation projects for their contributions to the community.
