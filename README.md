# BIRD <img src="bird_logo.png" alt="BIRD" height="25">
Behavior-Informed Representation Diffusion for Sequential Recommendation 
***

## 📌 Overview
![](MBSR.png)
***

## 🧩 Framework Illustration
![](BIRD.png)
***

## ⚙️ Requirements
- python==3.7.16
- pytorch==1.13.1
- numpy==1.21.5
- faiss-gpu==1.7.2
- CUDA 11.7
***

## 🗂️ Dataset
Our evaluation is conducted on the following two datasets:
* The **QK-Video** and **QK-Article** datasets provided in **Tenrec: A Large-scale Multipurpose Benchmark Dataset for Recommender Systems (NeurIPS'22)**, sourced from the Tencent platform. More details about the original data can be found [here](https://github.com/yuangh-x/2022-NIPS-Tenrec).
* The **Taobao** user behavior dataset provided by Alibaba, which can be accessed [here](https://tianchi.aliyun.com/dataset/649).
***

## 🚀 Commands
Our implementation code is tested on Tesla V100 PCIE GPU Platform with 32 GB memory and has some references from the source codes of [ICLRec](https://github.com/salesforce/ICLRec) and [RecBole](https://github.com/RUCAIBox/RecBole).

### Supported options
- `--backbone` supports `SA`, `GRU`, and `CNN`
- `--aug_type` supports `None` and `BIRD`
- `--mode` supports `SR`, `MBSR`, and `BSSR`

### Backbone-only training
For **backbone-only** training, use `--aug_type=None` or omit `--aug_type` directly.
```bash
python main.py --dataset=QKV --backbone=SA
```

### BIRD training
For our **BIRD** framework, the required command form is:
```bash
python main.py --dataset=[QKV, QKA, UB] --backbone=SA --aug_type=BIRD --SSL=True --mode=[SR, MBSR, BSSR]
```

e.g.:
```bash
python main.py --dataset=QKV --backbone=SA --aug_type=BIRD --SSL=True --mode=MBSR
```

### Evaluation
For **evaluation** from a saved checkpoint:
```bash
python main.py --dataset=QKV --backbone=SA --aug_type=BIRD --SSL=True --mode=MBSR --do_eval
```

If evaluating the BIRD setting, keep the BIRD-related arguments consistent with the checkpoint configuration.
***

## 📎 Citation
