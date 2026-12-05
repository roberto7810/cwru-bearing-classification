# Bearing Fault Classification Using Machine Learning

ICOM 6015 — Neural Networks and Deep Learning  
University of Puerto Rico, Mayagüez

## 1. Project Overview

This project compares two machine-learning approaches for classifying mechanical bearing faults using vibration measurements from the Case Western Reserve University (CWRU) Bearing Data Center.

The four classes are:

- Normal
- Inner Race Fault
- Ball Fault
- Outer Race Fault

Two classifiers are implemented:

1. Fast Fourier Transform (FFT) features with a Support Vector Machine (SVM).
2. A three-layer one-dimensional Convolutional Neural Network (1D-CNN) implemented using PyTorch.

## 2. Dataset

The experiment uses 16 CWRU vibration recordings sampled at 48 kHz.

Recordings are divided by motor load:

| Partition | Motor load | Windows |
|---|---|---:|
| Training | 0 HP | 236 |
| Validation | 1 HP | 472 |
| Testing | 2–3 HP | 946 |

The original `.mat` files belong in `data/raw/` and are excluded from Git.

The selected recording IDs are:

`97–100`, `109–112`, `122–125`, `135–138`.

## 3. Preprocessing

Each recording undergoes:

1. Resampling from 48 kHz to 12 kHz using polyphase FIR filtering.
2. Segmentation into non-overlapping windows of 1,024 samples.
3. Assignment of the corresponding bearing-fault label.
4. Normalization using the training-set mean and standard deviation.

The processed dataset is saved in:

`results/processed/dataset.npz`

Generate it using:

```bash
uv run python src/prepare_dataset.py
```

## 4. Environment

The project was developed using Python, NumPy, SciPy, scikit-learn, and PyTorch.

The CNN was trained using an NVIDIA RTX 5070 Ti GPU with CUDA.

Install the project's declared dependencies using:

```bash
uv sync
```

Run commands from the project root directory.

## 5. Training

### FFT + SVM

```bash
uv run python src/train_svm.py
```

This script extracts FFT magnitude features, trains an SVM, evaluates validation performance, and saves the trained model.

### CNN

```bash
CNN_SEED=42 uv run python src/train_cnn.py
```

Additional experiments used seeds `123` and `2026`.

The CNN uses three convolutional layers, batch normalization, ReLU activations, max-pooling, dropout, and the Adam optimizer.

The selected CNN checkpoint is:

`results/models/bearing_cnn_seed2026.pt`

## 6. Evaluation

To compare the saved classifiers:

```bash
uv run python src/evaluate_models.py
```

To measure inference latency:

```bash
uv run python src/measure_latency.py
```

### Final test results

| Metric | FFT + SVM | 1D-CNN |
|---|---:|---:|
| Balanced accuracy | 99.89% | 100% |
| Macro-F1 | 99.89% | 100% |
| Correct predictions | 945/946 | 946/946 |
| Median inference latency | 0.2243 ms | 0.2083 ms |

The SVM was evaluated on the CPU and the CNN on the GPU. Latency measurements exclude signal acquisition and preprocessing.

## 7. Validation

The following checks were performed:

- Verification of all 16 original recordings.
- Verification of window counts and class labels.
- Reconstruction of processed signals from original recordings.
- Verification of training-only normalization.
- Detection of exact duplicate windows across partitions.
- Review of the model-training implementations.
- Verification of saved model checkpoints.

The reusable model-checkpoint verification can be executed using:

```bash
uv run python tests/test_model_checkpoints.py
```

## 8. Figures

Generate the experimental figures using:

```bash
uv run python src/plot_results.py
```

Generated figures include the SVM confusion matrix, CNN confusion matrix, and inference-latency comparison.

## 9. Limitations

The recordings originate from a controlled experimental environment.

Separating recordings by motor load does not guarantee independence between underlying physical bearing defects.

Therefore, the reported results demonstrate classification performance under the selected CWRU conditions, not guaranteed generalization to unrelated machinery.

The CNN test result of 100% should be interpreted within these limitations.

The experiments used three random seeds with one CNN architecture and configuration. A broader hyperparameter comparison was not completed.

## 10. Reproducibility

The repository contains the source code and selected experimental artifacts.

Raw datasets and generated intermediate files are excluded from version control.

Running the preprocessing, training, and evaluation scripts reproduces the experimental workflow, subject to software, hardware, and numerical reproducibility differences.

## 11. Generative AI Disclosure

ChatGPT was used to assist with Python implementation, debugging, methodology explanations, verification procedures, and documentation.

The generated code and numerical results were checked using executable scripts. The project author remains responsible for reviewing the implementation, interpreting the experimental evidence, and verifying the final submission.
