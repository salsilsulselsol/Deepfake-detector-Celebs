<div align="center">

# 🎭 Deepfake Detection with Sequential Architectures

**A comparative study of DNN, BiLSTM, and Transformer encoders for video deepfake detection on Celeb-DF v2**

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-Celeb--DF%20v2-00A86B?style=for-the-badge)](https://www.kaggle.com/datasets/reubensuju/celeb-df-v2/)
[![License](https://img.shields.io/badge/License-MIT-yellow?style=for-the-badge)](LICENSE)

**Team Chronos** · GEMASTIK / Research Project

</div>

---

## 📖 Overview

This repository compares three deep-learning architectures for **video deepfake detection** on the
**Celeb-DF v2** dataset. Every video is reduced to a sequence of per-frame face embeddings, and the
models must decide whether a video is **REAL** or **FAKE** from its temporal pattern:

1. **Baseline DNN** — temporal 3D convolutions + attention over frame features (a strong non-recurrent baseline).
2. **BiLSTM** — bidirectional LSTM that reads the frame sequence forward and backward.
3. **Transformer Encoder** — self-attention over all frames at once.

All three notebooks contain the full pipeline: **feature extraction → training → optimal threshold search → evaluation → in-the-wild YouTube inference**.

---

## 🏆 Headline Results

| Model | AUC | Optimal Threshold | Accuracy | F1 (Fake) | F1 (Real) | Macro F1 |
| :-- | :---: | :---: | :---: | :---: | :---: | :---: |
| **DNN (Baseline)** | 0.9407 | 0.50 | 94.0% | 0.96 | 0.76 | 0.86 |
| **BiLSTM** | **0.9618** | 0.8811 | **96.0%** | **0.97** | **0.84** | **0.91** |
| **Transformer** | 0.9565 | 0.13 | 94.6% | **0.97** | 0.80 | 0.89 |

> **How to read the AUC column:** DNN reports the AUC on its held-out test split (980 videos; best validation AUC 0.9696).
> BiLSTM and Transformer report the best validation AUC on the 1,306-video hold-out split (best `val_auc` reached during training).
> Accuracy, F1, and Macro F1 are computed at each model's optimal threshold on that respective evaluation split.

<!-- -->
> **Label convention:** `1 = Real`, `0 = Fake`.

---

## 💡 Key Findings

- **BiLSTM wins on ranking quality.** It reaches the highest AUC (**0.9618**) and accuracy (**96.0%**), but only after raising the decision threshold to **0.8811** to keep the small Real class from being drowned out by the dominant Fake class.
- **Transformer separates the classes well at a surprisingly low threshold.** It reaches AUC **0.9565** and its optimal macro-F1 threshold is **0.13** (macro F1 **0.8856** at 94.64% accuracy), which means its raw probabilities are heavily shifted toward the Fake class.
- **Preprocessing matters for real-world inference.** When running on raw YouTube videos, bypassing ImageNet normalization (resize + tensor only) was necessary to match the feature distribution seen during training. On the same YouTube video (`W083nSzx1Rc`), the Transformer predicted **REAL at 59.54%** with normalization and flipped to **FAKE at 100.00%** (raw score 0.0000) without it.
- **Class imbalance is severe.** In the 6,529-video dataset only 890 videos are real (~13.6%). All models use `WeightedRandomSampler`; the DNN additionally uses `BCEWithLogitsLoss` with `pos_weight` derived from the class weights `[1.727, 0.273]`.

---

## 📂 Dataset

**Celeb-DF v2** — downloaded through `kagglehub` (`reubensuju/celeb-df-v2`).

| Split | Videos |
| :-- | :--: |
| Real (`Celeb-real` + `YouTube-real`) | 890 |
| Fake (`Celeb-synthesis`) | 5,639 |
| **Total** | **6,529** |

Splits used in the experiments (stratified on label, `random_state=42`):

| Model | Train | Validation | Test |
| :-- | :---: | :---: | :---: |
| DNN (70 / 15 / 15) | 4,570 | 979 | 980 |
| BiLSTM & Transformer (80 / 20) | 5,223 | 1,306 | — (reported on validation split) |

---

## 🔬 Methodology

### 1. Face cropping & feature extraction (shared by all models)

Each video is processed by `SmartVideoProcessor` (notebook `01_Baseline_DNN.ipynb`):

1. Uniformly sample frames with `np.linspace(0, total_frames - 1, num_frames)`.
2. **MTCNN** (`facenet-pytorch`, `keep_all=False`, `select_largest=True`) detects the largest face and crops it. If no face is found, the full frame is used as a fallback.
3. Resize to **224×224**, convert to tensor, and apply ImageNet normalization.
4. **EfficientNet-B0** (ImageNet weights, `features` + `avgpool`) embeds each face into a **1,280-dimensional** vector.
5. Features + label are cached per video as `.npy` files (`{'features': array, 'label': 0/1}`).

Extraction log: **6,529 videos processed, 0 skipped/errors**, ~1.0 second per video (1.04 it/s) on a Colab GPU (1:44:19 total).
The DNN notebook uses **20** frames per video; the BiLSTM and Transformer notebooks use **16** frames (pad / truncate to a fixed length).

### 2. Models

#### 2.1 Baseline DNN — `EnhancedEfficientFace`

A feature-based temporal network that operates entirely on the pre-computed 1,280-d embeddings:

| Stage | Detail |
| :-- | :-- |
| Temporal convolutions | 3 × `Conv3d(1280→512 / 512→512 / 512→512, kernel=(3,1,1), padding=(1,0,0))` + `BatchNorm3d` + `ReLU` |
| Temporal attention | `Conv3d(512→1, kernel=(3,1,1))` + `Sigmoid` |
| Channel attention | `Conv3d(512→64, 1×1)` → `ReLU` → `Conv3d(64→1, 1×1)` → `Sigmoid` |
| Spatial attention | `Conv3d(512→1, kernel=(1,3,3))` + `Sigmoid` |
| Pooling | Global average over time and spatial dims |
| Classifier | `512 → 256 → 128 → 64 → 1` with `LayerNorm`, `ReLU`, `Dropout(0.6 / 0.3 / 0.2)` |

#### 2.2 BiLSTM — `BiLSTMDetector`

```text
LSTM(input=1280, hidden=512, num_layers=2, dropout=0.3, bidirectional=True)
→ mean over time  (1024-d)
→ Linear(1024, 256) → ReLU → Dropout(0.5) → Linear(256, 1)
```

Captures temporal anomalies from both directions (past → future and future → past) and averages the hidden states over time before classification.

#### 2.3 Transformer Encoder — `TransformerDetector`

```text
Linear(1280 → 512)                       # feature projection
+ learnable positional embedding (1, 16, 512)
→ TransformerEncoderLayer(d_model=512, nhead=8, dim_feedforward=2048, dropout=0.5) × 3 layers
→ mean over frames (512-d)
→ Linear(512, 256) → ReLU → Dropout(0.5) → Linear(256, 1)
```

Self-attention lets every frame attend to every other frame simultaneously, focusing on the most suspicious temporal artifacts.

### 3. Training setup

| Setting | DNN | BiLSTM | Transformer |
| :-- | :--: | :--: | :--: |
| Optimizer | AdamW | AdamW | AdamW |
| Learning rate | 1e-4 | 1e-4 | 1e-4 |
| Weight decay | 1e-5 | 1e-5 | 1e-5 |
| Batch size | 32 | 32 | 32 |
| Epochs | 20 | 20 | 30 |
| Loss | `BCEWithLogitsLoss(pos_weight=…)` | `BCEWithLogitsLoss()` | `BCEWithLogitsLoss()` |
| Scheduler | `ReduceLROnPlateau(patience=3)` | — | `ReduceLROnPlateau(patience=5)` |
| Sequence length | 20 frames | 16 frames | 16 frames |
| Seed | 42 | 42 | 42 |
| Best checkpoint | by validation AUC | by validation AUC | by validation AUC |

Class imbalance is handled by `WeightedRandomSampler` in all three models.

---

## 📊 Detailed Evaluation

### DNN — test split (n = 980)

| Class | Precision | Recall | F1 | Support |
| :-- | :---: | :---: | :---: | :---: |
| Real | 0.81 | 0.72 | 0.76 | 134 |
| Fake | 0.96 | 0.97 | 0.96 | 846 |
| **Accuracy** | | | **0.94** | **980** |
| Macro avg | 0.88 | 0.85 | 0.86 | 980 |

- Test AUC: **0.9407** · Best validation AUC: **0.9696** (epoch 19) · Threshold: 0.50

### BiLSTM — validation split (n = 1,306)

| Class | Precision | Recall | F1 | Support |
| :-- | :---: | :---: | :---: | :---: |
| Fake | 0.98 | 0.97 | 0.97 | 1,128 |
| Real | 0.82 | 0.87 | 0.84 | 178 |
| **Accuracy** | | | **0.96** | **1,306** |
| Macro avg | 0.90 | 0.92 | 0.91 | 1,306 |

- Best validation AUC: **0.9618** (epoch 14) · Optimal threshold: **0.8811** (max F1 0.8415)

### Transformer — validation split (n = 1,306)

| Class | Precision | Recall | F1 | Support |
| :-- | :---: | :---: | :---: | :---: |
| Fake | 0.97 | 0.97 | 0.97 | 1,128 |
| Real | 0.81 | 0.80 | 0.80 | 178 |
| **Accuracy** | | | **0.95** | **1,306** |
| Macro avg | 0.89 | 0.88 | 0.89 | 1,306 |

- Best validation AUC: **0.9565** (epoch 26) · Optimal threshold: **0.13** (best macro F1 0.8856 at accuracy 0.9464)

### Threshold search

- **BiLSTM:** the notebook sweeps thresholds on the validation set to maximise F1 and reports the optimal threshold `0.8811` (`Maximum F1-Score: 0.8415`).
- **Transformer:** thresholds 0.10 → 0.99 (step 0.01) are swept maximising **macro F1** to compensate for the imbalanced classes; best `0.13`, accuracy `0.9464`.

### In-the-wild inference (YouTube)

The BiLSTM and Transformer notebooks end with an inference cell that downloads a YouTube video with
`yt-dlp`, extracts the same MTCNN + EfficientNet-B0 features, and classifies it.

| Video | Model | Preprocessing | Prediction | Raw score | Threshold |
| :-- | :-- | :-- | :--: | :--: | :--: |
| `youtube.com/watch?v=W083nSzx1Rc` | BiLSTM | no normalization | REAL (100.00%) | 1.0000 | 0.8811 |
| `youtube.com/watch?v=qOtwfpq18l0` | Transformer | ImageNet normalization | REAL (59.54%) | 0.5954 | 0.13 |
| `youtube.com/watch?v=qOtwfpq18l0` | Transformer | no normalization | FAKE (100.00%) | 0.0000 | 0.13 |

> The "no-normalize" finding: the in-the-wild cells first ran with the same preprocessing used during
> feature extraction, then were re-run without ImageNet normalization ("Uji Hipotesis Mismatch"). The
> repository's notebooks keep both variants so the experiment is reproducible.

---

## 📁 Repository Structure

```text
.
├── 01_Baseline_DNN.ipynb      # Feature extraction (MTCNN + EfficientNet-B0) + DNN baseline + eval
├── 02_BiLSTM.ipynb             # BiLSTM training, threshold search, eval, YouTube inference
├── 03_Transformer.ipynb        # Transformer encoder training, threshold search, eval, YouTube inference
├── requirements.txt
├── LICENSE
└── README.md
```

Every notebook keeps the executed outputs from the original Colab runs, so the reported numbers can
be checked directly in the cells without re-training.

| Notebook | Contains |
| :-- | :-- |
| `01_Baseline_DNN.ipynb` | Kaggle download of Celeb-DF v2, face cropping + EfficientNet-B0 feature extraction (6,529 videos), dataset split 70/15/15, `EnhancedEfficientFace`, training loop, test evaluation, random sample inference, prediction visualisation |
| `02_BiLSTM.ipynb` | Feature loading (16 frames), 80/20 split, `BiLSTMDetector`, training, optimal-threshold finder, final report + ROC/confusion matrix, random inference check, live YouTube inference (normalization vs no-normalization) |
| `03_Transformer.ipynb` | Feature loading (16 frames), 80/20 split, `TransformerDetector`, training, evaluation, threshold finder (macro F1), live YouTube inference (normalization vs no-normalization) |

---

## 🚀 Getting Started

### Option A — Google Colab (recommended, as used in the research)

1. Open notebook `01_Baseline_DNN.ipynb` in Colab and run the cells in order.
   - It mounts Google Drive, installs `kagglehub` and `facenet-pytorch`, downloads Celeb-DF v2
     (`reubensuju/celeb-df-v2`) and extracts the cached features.
   - Set your Kaggle credentials in the environment (the notebook reads `KAGGLE_USERNAME` and `KAGGLE_KEY`
     with placeholder fallbacks — **do not hardcode your key in the notebook**):
     ```python
     os.environ["KAGGLE_USERNAME"] = "your_kaggle_username"
     os.environ["KAGGLE_KEY"] = "your_kaggle_key"
     ```
2. Run `02_BiLSTM.ipynb` and `03_Transformer.ipynb` next; they read the same cached feature directory
   (`/content/drive/MyDrive/Chronos_Research/features_data_cropped` in the original run).
3. Adjust the Drive paths in the `CONFIG` cell if you use a different folder.

### Option B — Local environment

```bash
git clone https://github.com/salsilsulselsol/Deepfake-detector-Celebs.git
cd Deepfake-detector-Celebs
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

The notebooks use `google.colab.drive` and `!pip` cells, so for local execution replace the Drive mount
and `!pip` lines with a local directory, then run the notebooks with Jupyter.

---

## ⚙️ Requirements

See [`requirements.txt`](requirements.txt). Main dependencies: PyTorch + torchvision, `facenet-pytorch`
(MTCNN), `kagglehub`, `numpy`, `pandas`, `scikit-learn`, `matplotlib`, `seaborn`, `tqdm`, `opencv-python`,
`yt-dlp`.

Hardware: GPU (CUDA) is strongly recommended; the original run used a Colab GPU.

---

## 👥 Authors — Team Chronos

- **Faisal Nur Qolbi** — its.salll@upi.edu
- **Datuk Daneswara Raditya Samsura** — daneswara@upi.edu
- **Shizuka Maulia Putri** — mauliaputri23@upi.edu

---

## 🙏 Acknowledgments

This research is built upon the **Celeb-DF v2** dataset
([Kaggle: `reubensuju/celeb-df-v2`](https://www.kaggle.com/datasets/reubensuju/celeb-df-v2/)) and uses
pretrained weights from **EfficientNet-B0** (ImageNet) and **MTCNN** via `facenet-pytorch`.
Thanks to the open-source community for the tools and frameworks that made this study possible.

---

## 📜 License

Released under the [MIT License](LICENSE).
