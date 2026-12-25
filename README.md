# LiteMFace: A Parameter-Efficient Framework for Real-Time Multi-Task Face Analysis

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![ONNX Runtime](https://img.shields.io/badge/ONNX%20Runtime-Edge%20Ready-005CED?logo=onnx&logoColor=white)](https://onnxruntime.ai/)
[![Paper](https://img.shields.io/badge/MDPI%20IoT-Submitted%202026-blue)](https://www.mdpi.com/2624-831X/7/4/110)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](#license)

Official PyTorch implementation of **LiteMFace**, a parameter-efficient multi-task face analysis framework designed for real-time edge deployment. From a single `112×112` facial image, LiteMFace simultaneously performs **7 face analysis tasks**:

1. **Face Verification / Recognition** (512-D L2-normalized identity embedding)
2. **Facial Expression Recognition** (7 basic expressions)
3. **Age Estimation** (continuous age via Deep Label Distribution Learning)
4. **Gender Recognition** (binary classification)
5. **Ethnicity / Race Recognition** (5 classes)
6. **Multi-Label Facial Attribute Estimation** (40 CelebA binary attributes across 7 spatial groups)
7. **3D Head Pose Estimation** (6D orthogonal rotation $\rightarrow$ Roll, Pitch, Yaw)

---

## Key Highlights

* **Edge-Optimized Architecture:** Replaces heavy transformer decoders with a lightweight **Softmax-Normalized Scalar Weighted Multi-Scale Fusion** module (`0.03–0.06 GFLOPs`) and compact **CBAM-enhanced task subnets** with pointwise channel compression for grouped attribute prediction.
* **Two-Stage Anti-Forgetting Training Paradigm:** Pretrains the shared backbone on large-scale face verification (MS1MV2 + AdaFace), then performs joint multi-task fine-tuning with **staged backbone freezing**, **$10\times$ lower differential backbone learning rate**, **task/class-balanced weighted sampling**, and **homoscedastic uncertainty loss weighting**.
* **Real-Time Speed on GPU & Edge CPU:**
  * **LiteMFace-B (`DaViT-T`, 32.35M params):** `600 FPS` on an NVIDIA T4 GPU (`BS=64`, FP32) and `592.02 ms` (`1.69 FPS`) on a CPU-only Raspberry Pi 400 (`BS=1`, FP32 ONNX).
  * **LiteMFace-S (`MobileViTV3`, 11.39M params):** `1408 FPS` on an NVIDIA T4 GPU (`BS=64`, FP32) and `230.35 ms` (`4.34 FPS`) on a CPU-only Raspberry Pi 400—**9.76× faster than FaceXFormer** and **4.35× faster than SwinFace**.
* **Competitive Accuracy & Fairness:** Achieves **1.50 MAE** on MORPH age estimation, **96.47%** mean verification accuracy across 5 benchmarks, **95.87%** FairFace gender accuracy, **89.86%** RAF-DB expression accuracy, and **0.00%** White vs. Non-White age accuracy discrepancy on FairFace.

---

## Architecture Overview

<!-- Add your architecture diagram here once pushed to the repo, e.g.: -->
<!-- ![LiteMFace Architecture](assets/litemface_architecture.png) -->

1. **Shared 4-Stage Backbone:** Extracts hierarchical multi-scale feature maps at `56×56`, `28×28`, `14×14`, and `7×7` (`DaViT-T` for LiteMFace-B; `MobileViTV3` for LiteMFace-S).
2. **Face Recognition Subnet:** Operates directly on high-level Stage 3 features (`7×7×dim₃`) via `GAP → Dense → BN → Dense → BN → L2 Norm` to preserve identity discriminability.
3. **Weighted Multi-Scale Fusion (`ScalarWeightedFusion`):** Aligns Stages 0–3 to a unified `7×7×dim_h` tensor (`dim_h = 768` for LiteMFace-B, `512` for LiteMFace-S) using strided depthwise-separable convolutions and `1×1` projections, combining them via learnable softmax-normalized scalar weights ($w_0 \dots w_3$).
4. **Task-Specific Subnets:** Each non-verification head applies **CBAM** (Channel + Spatial Attention) followed by `GAP` and lightweight `Dense + BN` layers sized to task complexity (`128` for age/gender, `256` for race/pose, `512` for expression). Attribute estimation decomposes the 40 CelebA attributes into **7 spatial groups** (`Whole`, `Hair`, `Eyes`, `Nose`, `Cheek`, `Mouth`, `Neck`), using a `1×1` pointwise convolution (`dim_a = 128`) before CBAM to keep parameter overhead minimal.

---

## Benchmark Results

### Efficiency & Edge Latency (FP32, Excluding Preprocessing)

| Model | Backbone | Params (M) | GFLOPs | T4 GPU FPS (`BS=64`) | RPi 400 Latency (`BS=1`, ONNX) | RPi 400 FPS (`BS=1`) | Tasks |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| FaceXFormer | Swin-B | 109.29 | 114.00 | 173.63 | 2248.22 ± 24.41 ms | 0.44 | 10 |
| Faceptor | ViT-B | 103.20 | — | — | — | — | 7 |
| SwinFace | Swin-T | 67.81 | 6.11 | 552.46 | 1002.19 ± 14.22 ms | 1.00 | 5 |
| **LiteMFace-B** | **DaViT-T** | **32.35** | **4.60** | **600** | **592.02 ± 11.65 ms** | **1.69** | **7** |
| **LiteMFace-S** | **MobileViTV3** | **11.39** | **1.51** | **1408** | **230.35 ± 7.84 ms** | **4.34** | **7** |

### Multi-Task Predictive Performance

| Task | Benchmark (Metric) | LiteMFace-B | LiteMFace-S |
| :--- | :--- | :---: | :---: |
| **Face Verification** | LFW (Acc $\uparrow$) | **99.71%** | 99.61% |
| | CPLFW (Acc $\uparrow$) | **93.30%** | 92.01% |
| | CALFW (Acc $\uparrow$) | **95.95%** | 95.08% |
| | CFP-FP (Acc $\uparrow$) | **95.83%** | 95.71% |
| | AgeDB-30 (Acc $\uparrow$) | **97.58%** | 96.70% |
| | **5-Benchmark Mean** (Acc $\uparrow$) | **96.47%** | 95.82% |
| **Facial Expression** | RAF-DB (Acc $\uparrow$) | **89.86%** | 88.91% |
| **Age Estimation** | MORPH (MAE $\downarrow$) | **1.50** | 1.76 |
| | UTKFace (MAE $\downarrow$) | **4.27** | 4.38 |
| **Gender Recognition** | FairFace (Acc $\uparrow$) | **95.87%** | 95.48% |
| **Attribute Estimation** | CelebA (Acc $\uparrow$) | 91.24% | **91.29%** |
| **Head Pose Estimation** | BIWI (Mean MAE $\downarrow$) | 5.17° *(Y: 6.50, P: 4.87, R: 3.83)* | **4.57°** *(Y: 6.09, P: 5.07, R: 3.52)* |
| **Demographic Fairness** | FairFace Age Discrepancy ($\Vert{}\Delta\Vert{} \downarrow$) | **0.00%** | 0.98% |
| | FairFace Gender Discrepancy ($\Vert{}\Delta\Vert{} \downarrow$) | 1.38% | **0.49%** |

---

## Repository Structure

```text
LiteMFace/
├── pretrain.py                  # Stage 1: PyTorch Lightning face recognition pretraining (AdaFace)
├── train_LiteMFace.py           # Stage 2: Joint multi-task fine-tuning script
├── inference_LiteMFace.py       # Standalone single-image CLI inference & FLOPs/param profiling
├── LiteMFace Model Testing.ipynb # Full benchmark evaluation, ONNX export, and Grad-CAM notebook
├── datasets.py                  # Unified dataset wrappers & MegaWeightedRandomSampler
├── augmentation.py              # Task-specific online data augmentation pipelines
├── eval.py                      # Evaluation metrics for all 7 tasks + FairFace bias evaluation
├── backbones/                   # Shared hierarchical backbones (DaViT-T, MobileViTV3, etc.)
├── configs/
│   └── LiteMFace/               # Training & model hyperparameter configs (LiteMFace-B / LiteMFace-S)
├── multitask/
│   ├── face_recognition_subnet.py
│   └── LiteMFace/
│       ├── model.py             # LiteMFace model definition
│       ├── multiscale_fusion.py # ScalarWeightedFusion & ablation fusion variants
│       └── subnets.py           # CBAM-based task-specific & grouped attribute subnets
├── utility_scripts/
│   ├── face_recognition_heads.py
│   ├── losses.py                # DLDL, Geodesic, Asymmetric, and task losses
│   ├── loss_weighing.py         # UncertaintyLoss & DynamicWeightAverage
│   ├── pose_estimation_utilities.py
│   ├── age_estimation_utilities.py
│   └── model_stats.py
└── requirements.txt
```

---

## Installation

Python 3.10+ and PyTorch 2.x with CUDA support are recommended.

```bash
git clone [https://github.com/](https://github.com/)<your-username>/LiteMFace.git
cd LiteMFace

# Install core dependencies
pip install -r requirements.txt

# Install additional packages used for augmentation, profiling, visualization, and ONNX export
pip install opencv-python albumentations timm tqdm matplotlib seaborn fvcore grad-cam onnx onnxruntime
```

---

## Data Preparation

All datasets are publicly available from their original sources. Align and tightly crop all datasets using **MTCNN** except **CelebA**, which uses the official aligned-and-cropped `img_align_celeba` (`178×218`) release to preserve hair, hat, and neck context. All inputs are resized online to `112×112` and normalized to `[-1, 1]` (`mean=0.5, std=0.5`).

Organize each dataset with an `Images/` directory and a `labels.csv` file under `data/datasets/`:

```text
data/datasets/
├── face recognition/
│   ├── ms1mv2/        # Train (5,822,653 images)
│   ├── lfw/           # Test (6K pairs)
│   ├── calfw/         # Test (6K pairs)
│   ├── cplfw/         # Test (6K pairs)
│   ├── cfp_fp/        # Test (7K pairs)
│   └── agedb30/       # Test (6K pairs)
├── emotion recognition/
│   ├── AffectNet/     # Train (283,901 images)
│   ├── FERPlus/       # Train (28,221 images)
│   └── RAF_DB/        # Train (12,271) / Test (3,068)
├── age gender and race estimation/
│   ├── IMDB_WIKI/     # Train (285,946 images)
│   ├── UTKFace/       # Train (21,317) / Test (2,369)
│   ├── MORPH/         # Train+Val (45,013) / Test (5,002)
│   └── FairFace/      # Train (86,744) / Test (10,954)
├── attribute recognition/
│   └── CelebA/        # Train+Val (182,637) / Test (19,962)
└── head pose estimation/
    ├── 300W_LP/       # Train (122,450 images)
    └── BIWI/          # Test (13,252 images)
```

---

## Pretrained Checkpoints

Download the pretrained checkpoints and place them under `data/models/`:

| Variant | Backbone | Fusion Dim | Params | Checkpoint |
| :--- | :--- | :---: | :---: | :---: |
| **LiteMFace-B** | DaViT-T | 768 | 32.35M | https://drive.google.com/drive/folders/1cPpsgVTJTZtgdqVoPE8xVa803kuQem1E?usp=drive_link |
| **LiteMFace-S** | MobileViTV3 | 512 | 11.39M | https://drive.google.com/drive/folders/1rsM0ZpohJflkLn-6PKVpzTNpgj0nCkPW?usp=drive_link |

---

## Training

LiteMFace uses a two-stage training pipeline.

### Stage 1: Face Recognition Pretraining

1. In `pretrain.py`, select the desired MS1MV2 pretraining config (`davit_t` for LiteMFace-B or `mobilevit_v3` for LiteMFace-S) and set `image_size = 112`.
2. Run pretraining:

```bash
python pretrain.py
```

Pretrained weights (`backbone.pth`, `recognition_subnet.pth`, and `margin_head.pth`) are saved to `data/models/pretrained models/<backbone>_<head>_<dataset>/`.

### Stage 2: Joint Multi-Task Fine-Tuning

1. In `train_LiteMFace.py`, import the desired config from `configs/LiteMFace/` (default: `LiteMFace-B` with `DaViT-T` and `scalar_weighted` fusion at `dim=768`).
2. Launch training:

```bash
python train_LiteMFace.py
```

* Training automatically resumes if `checkpoints/<output_folder_name>/model.pth` exists.
* Final model weights are saved to `data/models/<output_folder_name>/model.pth`, and task uncertainty weight curves are plotted to `data/figures/MultiTask Training/<output_folder_name>/`.

---

## Inference

Run single-image inference across all 7 tasks and print parameter/GFLOPs statistics:

```bash
python inference_LiteMFace.py \
  --weights_path data/models/LiteMFace_mobilevit_v3_b_scalar_weighted_dim_512/model.pth \
  --img data/images/sample.jpg
```

> **Note:** `inference_LiteMFace.py` loads the `LiteMFace-S` (`MobileViTV3`) config by default. To run `LiteMFace-B` (`DaViT-T`), update the `config` import at the top of `inference_LiteMFace.py` to point to the `davit_t` config file.

Example output:
```text
Total FLOPs: 1.508 GFLOPs
Total Parameters: 11.390 M
Emotion: happiness
Age: 26.4
Gender: Female
Race: White
Attributes:
Attractive
Heavy_Makeup
Smiling
Young
Head pose:
Roll: -1.82
Pitch: 3.14
Yaw: 5.47
```

---

## Evaluation, ONNX Export & Grad-CAM

Open `LiteMFace Model Testing.ipynb` to:
* Evaluate all 11 test benchmarks (5 verification sets via 10-fold CV with Flip-TTA, RAF-DB, MORPH, UTKFace, FairFace, CelebA, and BIWI).
* Run demographic fairness analysis on FairFace (`eval.evaluate_bias_fairface`).
* Export `LiteMFace-B` / `LiteMFace-S` to **ONNX (`opset_version=17`, FP32)** for edge deployment with ONNX Runtime (e.g., Raspberry Pi 400).
* Generate **Grad-CAM** attention maps over `model.feature_fusion` for each task subnet.

## Citation

If you find this work useful in your research, please consider citing:

```bibtex
@Article{iot7040110,
AUTHOR = {Jarullah, Thoalfeqar Gatea and Mohammad, Ahmad Saeed},
TITLE = {LiteMFace: A Parameter-Efficient Framework for Real-Time Multi-Task Face Analysis},
JOURNAL = {IoT},
VOLUME = {7},
YEAR = {2026},
NUMBER = {4},
ARTICLE-NUMBER = {110},
URL = {https://www.mdpi.com/2624-831X/7/4/110},
ISSN = {2624-831X},
DOI = {10.3390/iot7040110}
}
```
 

## Acknowledgments

This work was supported by the Department of Computer Engineering, College of Engineering, Mustansiriyah University, Baghdad, Iraq. Some backbone and attention components build upon open-source implementations of DaViT, MobileViTV3, AdaFace, CBAM, and Grad-CAM.

## License

This project is released under the MIT License. The accompanying manuscript is submitted under the Creative Commons Attribution (CC BY) license.
