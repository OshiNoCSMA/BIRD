# BIRD

This repository is an anonymous review release for the BIRD method.

***

## 📌 Overview

This release keeps the public runtime paths needed for:

- backbone-only training and evaluation with `--aug_type=None`
- BIRD training and evaluation with `--aug_type=BIRD`

The currently supported backbone models are:

- `SA`
- `GRU`
- `CNN`

Baseline-specific runtime branches, logs, checkpoints, and other experiment by-products are not included in this release.

***

## 🧩 Framework Illustration

Illustration figures can be inserted here if they are included in the anonymous package.

<!-- Example:
![](BIRD.png)
-->

***

## ⚙️ Requirements

Please prepare a Python environment with the dependencies used by this repository, including:

- Python
- PyTorch
- NumPy
- FAISS
- PyYAML

The code should be run with a CUDA-compatible PyTorch installation when GPU training or evaluation is needed.

***

## 🗂️ Dataset

This repository only keeps the code and configuration needed to run the public BIRD pipeline.

When dataset redistribution is restricted, only dataset format descriptions or preprocessing instructions should be shared in the public package. Raw data files should be distributed only when permitted by the corresponding dataset license or usage policy.

***

## 🚀 Commands

### Supported options

- `--backbone` supports `SA`, `GRU`, and `CNN`
- `--aug_type` supports `None` and `BIRD`

### Backbone-only training

For backbone-only training, use `--aug_type=None` or omit `--aug_type` directly.

For example:

```bash
python main.py --dataset=QKV --backbone=SA
```

### BIRD training

For the BIRD pipeline, the required command form is:

```bash
python main.py --dataset=... --backbone=SA --aug_type=BIRD --SSL=True --mode=MBSR
```

Example:

```bash
python main.py --dataset=QKV --backbone=SA --aug_type=BIRD --SSL=True --mode=MBSR
```

### Evaluation

For evaluation from a saved checkpoint:

```bash
python main.py --dataset=QKV --backbone=SA --do_eval
```

If evaluating the BIRD setting, keep the BIRD-related arguments consistent with the checkpoint configuration.

***

## 🔒 Scope of This Release

- keeps `aug_type=None`
- keeps `aug_type=BIRD`
- keeps backbones `SA`, `GRU`, and `CNN`
- removes public support for other baseline-specific runtime paths
- excludes logs, checkpoints, cached artifacts, and similar generated files from version control

***

## 📝 Notes for Public Sharing

- Share code only when the review or release policy allows it.
- Do not publish checkpoints, logs, or cached augmentation artifacts unless they are intended for release.
- Add a proper license and third-party notices before any full public release.

***

## 📎 Citation

Citation information can be added in the camera-ready or public version.
