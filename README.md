# CNN Image Classification with Knowledge Distillation on SVHN

A PyTorch implementation of **Knowledge Distillation (KD)** for image classification on the Street View House Numbers (SVHN) dataset. This project compresses a deep **ResNet110** teacher network (~1.7M parameters) into a custom lightweight **TinyCNN** student network (~50K parameters), improving student accuracy by **+2.01 percentage points** over standard training.

*Developed as part of the course "Kunstig intelligens værktøjer (AI Tools)" at the University of Southern Denmark (SDU), 2025.*

## Results

Evaluated on the cropped 32×32 SVHN test set after 15 epochs:

| Model | Parameters | Learning Rate | Test Accuracy | Test Loss |
| :--- | :---: | :---: | :---: | :---: |
| **Teacher (ResNet110)** | ~1.7M | 0.01 | **95.36%** | 0.19 |
| **Student w/ KD (TinyCNN)** | ~50K | 0.01 | **88.42%** | 0.42 |
| **Student w/o KD (TinyCNN)** | ~50K | 0.001 | 86.41% | 0.46 |

**Key Observations:**
- **Higher Accuracy:** Knowledge distillation boosts the lightweight student model from 86.41% to 88.42% without adding any inference overhead.
- **Faster Convergence:** The distilled student closely follows the teacher's early learning curve, reaching >83% accuracy by epoch 3 (compared to ~66% without KD).
- **Better Class Separation:** Confusion matrix analysis shows notably fewer misclassifications between visually similar digits (e.g., `7` vs. `1` and `8` vs. `9`).

## Methodology

### Architectures
- **Teacher (`ResNet110`):** CIFAR-10 ResNet variant adapted for 32×32 RGB inputs (based on [He et al.](https://arxiv.org/abs/1512.03385) and [akamaster/pytorch_resnet_cifar10](https://github.com/akamaster/pytorch_resnet_cifar10)).
- **Student (`TinyCNN`):** Custom 3-layer convolutional network (`3→16→32→64` channels) with ReLU activations, 2×2 MaxPooling, Adaptive Average Pooling, and a single linear classification head.

### Knowledge Distillation Loss
The student is trained using a weighted combination of Cross-Entropy Loss (hard ground-truth labels) and Kullback–Leibler (KL) Divergence Loss (softened teacher logits):

$$\mathcal{L}_{total} = \alpha \cdot T^2 \cdot \mathcal{L}_{KL}\left(\sigma\left(\frac{z_s}{T}\right) \,\Big\|\, \sigma\left(\frac{z_t}{T}\right)\right) + (1 - \alpha) \cdot \mathcal{L}_{CE}(z_s, y)$$

### Hyperparameters
- **Dataset:** SVHN (`32×32` cropped digits), normalized per RGB channel (`mean=(0.4377, 0.4438, 0.4728)`, `std=(0.1980, 0.2010, 0.1970)`)
- **Optimizer:** Adam (`betas=(0.9, 0.999)`)
- **Batch Size:** `128`
- **Epochs:** `15`
- **Temperature (`T`):** `4.0`
- **Distillation Weight (`α`):** `0.7`

## Getting Started

### 1. Clone the repository
```bash
git clone [https://github.com/](https://github.com/)<your-username>/svhn-knowledge-distillation.git
cd svhn-knowledge-distillation
