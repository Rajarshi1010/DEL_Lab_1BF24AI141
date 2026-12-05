# Deep Learning Lab (`24AM5PCDEL`)

This repository contains the 6 lab programs and generated outputs for the **Deep Learning (`24AM5PCDEL`)** course. Each program lives in its own folder with a standalone `main.py` script and an `outputs/` directory holding the saved plots and console logs.

---

## Repository Structure

```text
.
├── .gitignore
├── README.md
├── program_1_optimization_regularization/
│   ├── main.py
│   └── outputs/
├── program_2_hf_and_cnn_basics/
│   ├── main.py
│   └── outputs/
├── program_3_residual_cnn_transfer_gradcam/
│   ├── main.py
│   └── outputs/
├── program_4_text_cnn_agnews/
│   ├── main.py
│   └── outputs/
├── program_5_numpy_rnn_bptt_mfcc/
│   ├── main.py
│   └── outputs/
└── program_6_rnn_lstm_gru_sentiment/
    ├── main.py
    └── outputs/
```

Downloaded datasets (`FashionMNIST`, `CIFAR-10`, `AG News`, `SST-2`, `FSDD`) are stored in a shared `data/` folder and excluded from git via `.gitignore` along with `.venv/` and `__pycache__/`.

---

## Setup & Running

Create and activate the virtual environment (Windows PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install the dependencies (CUDA build of PyTorch used here, or standard PyTorch for CPU):

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install numpy matplotlib scikit-learn scipy datasets huggingface_hub pillow
```

Run any program from the repository root:

```powershell
python .\program_1_optimization_regularization\main.py
```

---

## Programs

### 1. Optimization, Regularization & Residual MLPs
**Folder:** [`program_1_optimization_regularization/`](./program_1_optimization_regularization/main.py)

- Implemented Batch, Stochastic, and Mini-Batch Gradient Descent in NumPy on a synthetic regression dataset (`Final MSE: Batch = 0.04826, SGD = 0.04113, Mini-Batch = 0.04067`).
- Trained an MLP on a Fashion-MNIST subset (6,000 train / 2,000 test) comparing `SGD + Nesterov`, `RMSprop`, and `Adam` with constant learning rates vs. `StepLR` annealing (`RMSprop + StepLR` reached `85.75%` validation accuracy).
- Demonstrated overfitting on a smaller subset (1,200 samples: `99.00%` train vs. `80.50%` val accuracy) and evaluated Dropout (`0.4`), L2 regularization (`weight_decay=5e-3`), data augmentation (`RandomHorizontalFlip`, `RandomAffine`), and early stopping (triggered at epoch 24).
- Compared a deep Plain MLP (`84.50%`) against a Residual MLP (`84.90%`) under identical training settings.

**Outputs:** [`gd_variants.png`](./program_1_optimization_regularization/outputs/gd_variants.png) · [`optimizers_lr.png`](./program_1_optimization_regularization/outputs/optimizers_lr.png) · [`regularization_early_stopping.png`](./program_1_optimization_regularization/outputs/regularization_early_stopping.png) · [`plain_vs_residual_mlp.png`](./program_1_optimization_regularization/outputs/plain_vs_residual_mlp.png) · [`output.txt`](./program_1_optimization_regularization/outputs/output.txt)

---

### 2. Hugging Face Hub, NumPy Conv/Pool & Basic CNN
**Folder:** [`program_2_hf_and_cnn_basics/`](./program_2_hf_and_cnn_basics/main.py)

- Loaded a subset of `uoft-cs/cifar10` using `datasets.load_dataset` and inspected the `microsoft/resnet-18` model card using `huggingface_hub.ModelCard`.
- Implemented 2D convolution (`conv2d_numpy`) and 2D max-pooling (`maxpool2d_numpy`) from scratch in NumPy, checking output shapes across kernel sizes (`3x3`, `5x5`), strides (`1`, `2`), and paddings (`0`, `1`, `2`).
- Built and trained a 3-layer PyTorch CNN on a CIFAR-10 subset (10,000 train / 2,000 test) for 15 epochs, reaching a peak test accuracy of `66.90%`.

**Outputs:** [`numpy_conv_pool.png`](./program_2_hf_and_cnn_basics/outputs/numpy_conv_pool.png) · [`cifar10_basic_cnn.png`](./program_2_hf_and_cnn_basics/outputs/cifar10_basic_cnn.png) · [`output.txt`](./program_2_hf_and_cnn_basics/outputs/output.txt)

---

### 3. Residual CNNs, Transfer Learning & Grad-CAM
**Folder:** [`program_3_residual_cnn_transfer_gradcam/`](./program_3_residual_cnn_transfer_gradcam/main.py)

- Compared Plain CNNs (with and without BatchNorm + data augmentation: `45.50%` vs. `57.65%`) and a Residual CNN (`52.10%`) on a CIFAR-10 subset.
- Evaluated transfer learning with a pretrained `ResNet-18`: frozen feature extraction (`70.30%` test accuracy) vs. partial fine-tuning of `layer4` and `fc` (`81.50%` test accuracy).
- Visualized intermediate feature maps from `layer4` and Grad-CAM heatmaps on sample test images.

**Outputs:** [`plain_vs_residual_cnn.png`](./program_3_residual_cnn_transfer_gradcam/outputs/plain_vs_residual_cnn.png) · [`transfer_learning.png`](./program_3_residual_cnn_transfer_gradcam/outputs/transfer_learning.png) · [`feature_maps.png`](./program_3_residual_cnn_transfer_gradcam/outputs/feature_maps.png) · [`gradcam.png`](./program_3_residual_cnn_transfer_gradcam/outputs/gradcam.png) · [`output.txt`](./program_3_residual_cnn_transfer_gradcam/outputs/output.txt)

---

### 4. Multi-Kernel 1D CNN & Spelling-Error Robustness on AG News
**Folder:** [`program_4_text_cnn_agnews/`](./program_4_text_cnn_agnews/main.py)

- Trained a Mean-Pooled embedding baseline and a Multi-Kernel 1D CNN (filter sizes `3, 4, 5`) on 12,000 AG News training examples and 2,000 test examples.
- Added a **Noise Robustness / Dataset Augmentation** extension that injects random token dropout during training and evaluates robustness on a spelling-error corrupted test set (`add_spelling_errors`).
- Ablation results:

| Model | Params | Clean Test Acc | Spelling-Error Test Acc |
| --- | ---: | ---: | ---: |
| Mean-Pool Baseline | 772,548 | 85.05% | 84.40% |
| Multi-Kernel 1D CNN | 818,244 | 84.75% | 83.50% |
| Multi-Kernel CNN + Noise Aug | 818,244 | 84.75% | **84.90%** (+1.40%) |

**Outputs:** [`agnews_comparison.png`](./program_4_text_cnn_agnews/outputs/agnews_comparison.png) · [`ablation_bar.png`](./program_4_text_cnn_agnews/outputs/ablation_bar.png) · [`output.txt`](./program_4_text_cnn_agnews/outputs/output.txt)

---

### 5. NumPy RNN, BPTT & Spoken Digit MFCC Classification
**Folder:** [`program_5_numpy_rnn_bptt_mfcc/`](./program_5_numpy_rnn_bptt_mfcc/main.py)

- Implemented a vanilla `tanh` RNN forward pass and Backpropagation Through Time (BPTT) purely in NumPy.
- Verified analytical gradients against central finite differences (`W_xh`, `W_hh`, `W_hy`, `b_h`, `b_y`), with all relative errors at or below `6.24e-10`.
- Plotted hidden-state evolution across time steps.
- Extracted 13-dimensional MFCC sequences (20 frames each) from the Free Spoken Digit Dataset (FSDD) using `scipy` and trained the NumPy RNN with RMSprop, reaching `99.00%` peak test accuracy (`93.50%` at epoch 45).

**Outputs:** [`hidden_state_evolution.png`](./program_5_numpy_rnn_bptt_mfcc/outputs/hidden_state_evolution.png) · [`mfcc_digit_classification.png`](./program_5_numpy_rnn_bptt_mfcc/outputs/mfcc_digit_classification.png) · [`output.txt`](./program_5_numpy_rnn_bptt_mfcc/outputs/output.txt)

---

### 6. SimpleRNN vs. LSTM vs. GRU, Gradient Clipping & SST-2 Sentiment
**Folder:** [`program_6_rnn_lstm_gru_sentiment/`](./program_6_rnn_lstm_gru_sentiment/main.py)

- Compared `SimpleRNN` (`100.00%`), `LSTM` (`70.80%`), and `GRU` (`100.00%`) on a `T=30` synthetic memory task.
- Demonstrated exploding gradients in a deep-step ReLU RNN (`max norm = 32,639,087,338.411`) and how `clip_grad_norm_(..., max_norm=1.0)` bounds gradient norms (`1.414`).
- Built an SST-2 sentiment classifier with explicit binary padding masks and compared architectures:

| Architecture | Best Val Acc | Params | Training Time |
| --- | ---: | ---: | ---: |
| Single LSTM (1L) | 75.46% | 389,570 | 9.69s |
| Stacked LSTM (2L) | 75.57% | 422,850 | 18.84s |
| Bi-LSTM (1L) | 75.23% | 422,978 | 16.87s |

**Outputs:** [`synthetic_memory.png`](./program_6_rnn_lstm_gru_sentiment/outputs/synthetic_memory.png) · [`gradient_norms_clipping.png`](./program_6_rnn_lstm_gru_sentiment/outputs/gradient_norms_clipping.png) · [`sentiment_comparison.png`](./program_6_rnn_lstm_gru_sentiment/outputs/sentiment_comparison.png) · [`output.txt`](./program_6_rnn_lstm_gru_sentiment/outputs/output.txt)
