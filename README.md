# BIRD <img src="bird_logo.png" alt="BIRD" height="30">
Behavior-Informed Representation Diffusion for Sequential Recommendation 
***

## 📌 Overview
![](moti_illustration_v3-eps-converted-to.pdf)
***

## 🧩 Framework Illustration
![](BIRD_framework_v2-eps-converted-to.pdf)
***

## ⚙️ Requirements
- Python
- PyTorch
- NumPy
- FAISS
***

## 🗂️ Dataset
We use the dataset provided in **Tenrec: A Large-scale Multipurpose Benchmark Dataset for Recommender Systems (NeurIPS'22)**, sourced from the Tencent platform. For more information about the original data, please refer to [here](https://github.com/yuangh-x/2022-NIPS-Tenrec).
***

## 🚀 Commands
Our implementation code is tested on Tesla V100 PCIE GPU Platform with 32 GB memory and has some references from the source codes of [ICLRec](https://github.com/salesforce/ICLRec) and [RecBole](https://github.com/RUCAIBox/RecBole).

### Supported options

- `--backbone` supports `SA`, `GRU`, and `CNN`
- `--aug_type` supports `None` and `BIRD`
- `--mode` supports `SR`, `MBSR`, and `BSSR`

### Backbone-only training
For backbone-only training, use `--aug_type=None` or omit `--aug_type` directly.

For example:

```bash
python main.py --dataset=QKV --backbone=SA
```

### BIRD training
For our BIRD framework, the required command form is:

```bash
python main.py --dataset=[QKV, QKA, UB] --backbone=SA --aug_type=BIRD --SSL=True --mode=[SR, MBSR, BSSR]
```

Example:

```bash
python main.py --dataset=QKV --backbone=SA --aug_type=BIRD --SSL=True --mode=MBSR
```

### Evaluation
For evaluation from a saved checkpoint:

```bash
python main.py --dataset=QKV --backbone=SA --aug_type=BIRD --SSL=True --mode=MBSR --do_eval
```

If evaluating the BIRD setting, keep the BIRD-related arguments consistent with the checkpoint configuration.
***

## 📎 Citation
***
