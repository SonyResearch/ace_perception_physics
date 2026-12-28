# Physics Models for Sim-to-Real Transfer in Professional-Level Robot Table Tennis

**Accepted to IEEE Robotics and Automation Letters (RA-L), 2026**

Christian Conti, Bilan Yang, Alexander Sigrist, Lorenzo Miele, Yamen Saraiji, Peter Dürr, and Naoya Takahashi  
*Sony AI*

[Paper (arXiv)](https://arxiv.org/abs/2606.28805) | [Project Page](https://ace.ai.sony/)

---

## Overview

This repository contains the code, physics parameter configurations, residual racket contact model training pipeline, and evaluation/plotting tools for the RA-L 2026 paper *"Physics Models for Sim-to-Real Transfer in Professional-Level Robot Table Tennis"*.

To bridge the sim-to-real gap across the wide range of speeds and spins encountered in professional-level table tennis, this work introduces three physics models:

1. **Aerodynamics Model**: Drag ($C_D$) and Magnus ($C_M$) coefficients parameterized as functions of speed (Reynolds number) and spin ratio.
2. **Table Contact Model**: Velocity-dependent coefficient of restitution capturing ball buckling, combined with sparse Lasso residual correction matrices (explicit values are documented in [`table_contact_matrices.md`](table_contact_matrices.md)).
3. **Racket Contact Model (RCM)**: An analytical base model with velocity-dependent normal and tangential restitution and torsional spin damping, augmented by a residual neural network exported to ONNX.

## Repository Structure

```text
physics/
├── ace_evaluation/             # Core physics models, identification, HDF5 pipeline, plotter, and figure scripts
│   ├── ace_evaluation/
│   │   ├── physics_models.py   # Unified config-driven implementations of aerodynamics, table, and racket models
│   │   ├── identification/     # Dev/test splitting, sample collection, parameter identification, and model checks
│   │   ├── models/             # Pre-trained ONNX residual racket contact models
│   │   ├── update_hdf5/        # HDF5 processing and model prediction update scripts
│   │   └── utilities/          # Data classes, integrators, and math/physics utilities
│   ├── data_plotter/           # Interactive PySide6/PyQtGraph desktop app for HDF5 trajectory exploration
│   └── publication_plots/      # Scripts to generate paper figures (Figs. 4–7)
├── residual_rcm/               # Training pipeline, Hydra config, and CSV dataset for the Residual NN RCM
│   ├── data/                   # Processed racket-contact dataset (refined_contacts_FK_train_processed.csv)
│   ├── scripts/                # Training and data pipeline scripts (PyTorch Lightning + Hydra)
│   └── proposed_model_config.yaml
├── configs/physics/            # Identified physics parameter YAML files and identification guide
│   ├── identified_dev.yaml     # Parameters identified on the dev split (final RA-L evaluation)
│   ├── paper_submitted.yaml    # Parameters from the initial submission
│   └── README.md               # Detailed dev/test identification & evaluation workflow
├── splits/
│   └── dev_test_split.json     # Shared recording-date 80/20 dev/test split across all data sources
└── table_contact_matrices.md   # Table contact residual correction matrices (4-sig-fig and full precision)
```

For module-specific documentation, see:
- [`ace_evaluation/README.md`](ace_evaluation/README.md) — evaluation toolkit overview
- [`configs/physics/README.md`](configs/physics/README.md) — parameter identification, dev/test split, and evaluation details
- [`residual_rcm/README.md`](residual_rcm/README.md) — residual neural network RCM training
- [`ace_evaluation/data_plotter/README.md`](ace_evaluation/data_plotter/README.md) — interactive desktop plotter

## Installation

Python >= 3.10 is required.

### Evaluation & Identification Toolkit (`ace_evaluation`)

```bash
cd ace_evaluation
pip install -e .

# Optional: install GUI dependencies for the interactive desktop plotter
pip install -e ".[gui]"
```

### Residual NN Racket Contact Model (`residual_rcm`)

```bash
pip install -r residual_rcm/requirements.txt
```

## Usage

### 1. Train the Residual NN Racket Contact Model

Run from the `physics/` directory:

```bash
# Default training run (exports ONNX model to ./outputs/YYYY-MM-DD/HH-MM-SS/)
python residual_rcm/scripts/train_model.py
```

To train using the shared recording-date dev/test split and the dev-identified base model parameters (matching the final RA-L evaluation):

```bash
python residual_rcm/scripts/train_model.py \
    'general.split_file=${hydra:runtime.cwd}/splits/dev_test_split.json' \
    'general.physics_config=${hydra:runtime.cwd}/configs/physics/identified_dev.yaml' \
    neural_network.export_name=proposed_model_tangential_COR_residual_identified_dev \
    hydra.run.dir=outputs/residual_rcm_identified_dev
```

Copy the exported `.onnx` (and `.onnx.data`) files into `ace_evaluation/ace_evaluation/models/` to use them in evaluation.

### 2. Physics Parameter Identification & Evaluation

All models in `ace_evaluation` load their coefficients from YAML configs in [`configs/physics/`](configs/physics/). Run from `ace_evaluation/` with `<hdf5_root>` pointing to the HDF5 match dataset:

```bash
# 1. Collect observations for identification
python -m ace_evaluation.identification.collect \
    --data_root <hdf5_root> \
    --out_dir ../outputs/identification/samples

# 2. Identify aerodynamics, table, and racket base models on the dev split -> configs/physics/identified_dev.yaml
python -m ace_evaluation.identification.identify \
    --samples_dir ../outputs/identification/samples

# 3. Recompute model predictions on a copy of the HDF5 dataset
python -m ace_evaluation.update_hdf5.update_predictions \
    --data_root <hdf5_root> \
    --physics_config identified_dev \
    --output_root <hdf5_out>

# 4. Generate publication figures on the held-out test dates (Figs. 4–6)
python -m publication_plots.publication_plots <hdf5_out> \
    --split test \
    --output-dir plots/identified_dev_test

# 5. Evaluate end-to-end landing position error on test dates (Fig. 7; --model nakashima | durr | proposed)
python publication_plots/physics_paper_eval_script.py \
    --data-dir <hdf5_out> \
    --scan-dir <hdf5_out> \
    --split test \
    --model proposed \
    --save plots/landing_proposed.pdf
```

See [`configs/physics/README.md`](configs/physics/README.md) for full details on the dev/test split, consistency checks (`check_models`), and reproducing the submitted vs. final RA-L configurations.

### 3. Interactive Trajectory Plotter

```bash
cd ace_evaluation
python data_plotter/app.py /path/to/hdf5/folder
```

## Citation

If you find this work useful in your research, please cite our IEEE RA-L paper:

```bibtex
@article{conti2026physics,
  title={Physics Models for Sim-to-Real Transfer in Professional-Level Robot Table Tennis},
  author={Conti, Christian and Yang, Bilan and Sigrist, Alexander and Miele, Lorenzo and Saraiji, Yamen and D{\"u}rr, Peter and Takahashi, Naoya},
  journal={IEEE Robotics and Automation Letters},
  year={2026},
  url={https://arxiv.org/abs/2606.28805}
}
```

## License

This project is licensed under the BSD 3-Clause License — see [`ace_evaluation/LICENSE`](ace_evaluation/LICENSE) and [`residual_rcm/LICENSE`](residual_rcm/LICENSE) for details.
