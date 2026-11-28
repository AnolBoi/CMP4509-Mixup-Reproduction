# Reproducing Mixup: Beyond Empirical Risk Minimization

**CMP4509 — Introduction to Deep Learning | Fall 2026**

A scaled-down reproduction of **Zhang et al., [*mixup: Beyond Empirical Risk Minimization* (ICLR 2018)](https://arxiv.org/abs/1710.09412)** using PyTorch and CIFAR-10.

We examine whether mixup improves generalization compared with standard empirical risk minimization (ERM), and whether its benefit persists when conventional image augmentation and normalization are added.

## Method

Mixup trains on interpolated pairs of images and labels:

$$
\tilde{x}=\lambda x_i+(1-\lambda)x_j,\qquad
\tilde{y}=\lambda y_i+(1-\lambda)y_j,
\qquad \lambda\sim\mathrm{Beta}(\alpha,\alpha).
$$

We use **α = 1.0**, randomly pair samples within each batch, and compute the equivalent weighted cross-entropy loss. Mixup is applied **only during training**.

## Experimental setup

| Setting | Value |
| --- | --- |
| Dataset | CIFAR-10 (32 × 32 RGB images, 10 classes) |
| Data split | 45,000 training / 5,000 validation / 10,000 test |
| Train/validation split seed | 42 |
| Architecture | SimpleCNN: 2 convolutional layers + 2 fully connected layers |
| Trainable parameters | 545,098 |
| Optimizer | Adam, learning rate 0.001 |
| Loss | Cross-entropy (weighted cross-entropy for mixup) |
| Batch size | 128 |
| Epochs | 30 per run |
| Random seeds | 42, 123, 456 |
| Checkpoints | Lowest validation loss (`best`) and epoch 30 (`final`) |

Each experiment contains **6 runs** (ERM and mixup × 3 seeds). We report mean ± **sample standard deviation** over the seeds. The official CIFAR-10 test set is kept separate from training and checkpoint selection.

The two experiments differ in their input pipelines:

| Pipeline | V1: baseline | V2: augmented |
| --- | --- | --- |
| Training images | `ToTensor()` | `RandomCrop(32, padding=4)` → `RandomHorizontalFlip()` → `ToTensor()` → `Normalize(...)` |
| Validation/test images | `ToTensor()` | `ToTensor()` → `Normalize(...)` |
| Normalization | None | Per-channel mean and std computed from the 45,000-image training subset |

Random crop and flip are never applied to validation or test images. Apart from preprocessing, the model and training configuration are unchanged between V1 and V2.

## Results

**CIFAR-10 test accuracy (%), mean ± sample SD across three seeds:**

| Experiment | Checkpoint | ERM | Mixup | Mixup − ERM |
| --- | --- | ---: | ---: | ---: |
| V1: `ToTensor()` only | Best | 71.35 ± 0.29 | **71.89 ± 0.30** | +0.54 pp |
| V1: `ToTensor()` only | Final | 68.93 ± 0.25 | **70.80 ± 0.74** | +1.87 pp |
| V2: augmentation + normalization | Best | **77.88 ± 0.86** | 76.38 ± 0.95 | −1.51 pp |
| V2: augmentation + normalization | Final | **77.77 ± 0.89** | 76.56 ± 0.66 | −1.22 pp |

In V1, mixup slightly improves best-checkpoint accuracy and reduces the deterioration seen in ERM toward the final epoch. In V2, both approaches improve, but ERM achieves higher accuracy than mixup under the same augmented training pipeline.

**Interpretation:** Mixup's benefit is conditional on the training setup. These experiments do **not** establish that mixup is generally unnecessary. V2 changes augmentation and normalization together, so their individual effects cannot be separated. Our CNN, training duration, optimizer, and fixed α also differ from the original paper's CIFAR-10 experiments.

### Figures

**V1 validation loss**

![V1 validation loss](figures/baseline/validation_loss.png)

**V1 vs. V2 test accuracy**

![Accuracy comparison](figures/augmentation/test_accuracy_v1_vs_v2.png)

Other figures and per-seed results are available in `figures/` and `results/`.

## Run the notebooks

**Recommended environment: Google Colab (free GPU).** The notebooks were run using a Colab NVIDIA Tesla T4 GPU. CIFAR-10 downloads automatically on first use.

1. [Open V1 in Google Colab](https://colab.research.google.com/github/AnolBoi/CMP4509-Mixup-Reproduction/blob/main/notebooks/01_mixup_baseline.ipynb) and select **Runtime → Change runtime type → T4 GPU** (or another available GPU).
2. Run all cells from top to bottom. This performs the six V1 runs, evaluates best/final checkpoints, saves CSV files and figures in `results_final/`, and downloads a ZIP archive.
3. [Open V2 in Google Colab](https://colab.research.google.com/github/AnolBoi/CMP4509-Mixup-Reproduction/blob/main/notebooks/02_mixup_augmentation.ipynb), confirm `QUICK_TEST = False`, then run all cells. This performs the six V2 runs and writes outputs to `results_aug/`.

Each notebook can be run independently. **Note:** the V2 comparison table contains fixed reference values from the recorded V1 results; rerun V1 separately to regenerate those values. The tracked `results/` and `figures/` directories contain copies of the completed experiments' outputs. Newly run notebooks write to `results_final/` and `results_aug/` instead.

### Dependencies

See [`requirements.txt`](requirements.txt). Google Colab normally provides the core Python and PyTorch packages. To use a local Python environment, install the requirements and select the corresponding Jupyter kernel. For an NVIDIA GPU, install a CUDA-compatible PyTorch build following the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

The final export cells use `google.colab.files.download`; when running locally, replace only that download step with a local file path or copy the created ZIP from disk. No changes to the experimental methodology are necessary.

## Repository structure

```text
notebooks/
  01_mixup_baseline.ipynb
  02_mixup_augmentation.ipynb
results/
  baseline/            # V1 CSV summaries and per-seed logs
  augmentation/        # V2 CSV summaries, comparison, and per-seed logs
figures/
  baseline/            # V1 plots
  augmentation/        # V2 plots and V1/V2 comparison
requirements.txt
.gitignore
README.md
```

Model checkpoint files (`.pth`) and the downloaded dataset are omitted from Git; the notebooks generate them when executed.

## Reference

Zhang, H., Cisse, M., Dauphin, Y. N., & Lopez-Paz, D. (2018). *mixup: Beyond Empirical Risk Minimization*. International Conference on Learning Representations (ICLR). [arXiv:1710.09412](https://arxiv.org/abs/1710.09412).
