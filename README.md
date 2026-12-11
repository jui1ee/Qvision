# QVision: Hybrid Quantum–Classical Image Classification

Exploratory study of how the depth of a Variational Quantum Circuit (VQC) affects binary handwritten-digit classification (digit 3 vs 8) in a hybrid quantum–classical pipeline. Runs on a classical state-vector simulator. No quantum advantage is claimed.

## Abstract

This project investigates a hybrid quantum–classical approach to binary handwritten-digit classification. Images from the scikit-learn digits dataset are reduced to four features using PCA. The features are angle-encoded into a four-qubit Variational Quantum Circuit (VQC), whose measurements are passed to a classical linear output layer. The hybrid model is compared with an RBF-SVM and an MLP. The effect of circuit depth (1, 2 and 3 variational layers) is evaluated on the validation set; the depth with the best validation F1 is then evaluated on the held-out test set.

## Method

`8×8 image → pixel scaling → PCA (4 comps) → angle scaling → RY AngleEmbedding → StronglyEntanglingLayers → ⟨Z⟩ ×4 → Linear(4→1)`

- **Data:** digits 3 and 8, 120 per class; stratified split 153 train / 39 validation / 48 test; seed 42.
- **PCA:** fitted on training data only; retains 53.25% of variance.
- **Training:** PennyLane `default.qubit`, PyTorch, Adam (lr 0.02), BCE with logits, 6 epochs, batch size 24.
- **Baselines:** RBF-SVM and MLP (32, 16), both on the same 4 PCA features.

## Results

**Depth ablation (validation, n = 39)**

| Depth | Accuracy | Precision | Recall | F1 | Train time (s) |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.5641 | 0.5833 | 0.3684 | 0.4516 | 1.07 |
| 2 | 0.5897 | 0.5882 | 0.5263 | 0.5556 | 0.94 |
| 3 | 0.9231 | 0.9444 | 0.8947 | 0.9189 | 1.24 |

**Test comparison (n = 48)**, depth 3 selected by validation F1:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Classical SVM | 0.9792 | 1.0000 | 0.9583 | 0.9787 |
| Classical MLP | 0.5000 | 0.0000 | 0.0000 | 0.0000 |
| Hybrid VQC (depth 3) | 0.8958 | 0.9130 | 0.8750 | 0.8936 |

| | |
|---|---|
| ![Depth ablation](plots/depth_ablation_validation.png) | ![Confusion matrix](plots/confusion_matrix.png) |

## Discussion

1. **Highest test F1:** the RBF-SVM (0.979), ahead of the hybrid VQC (0.894). The MLP scored 0.0.
2. **Depth and performance:** on validation, F1 rose with each layer (0.45 → 0.56 → 0.92), but only depth 3 was evaluated on the test set, and each depth was trained once.
3. **Depth and training time:** 1.07 s, 0.94 s, 1.24 s. Depth 2 was faster than depth 1, so time did not rise steadily with depth.
4. **Most misclassified class:** digit 8 (3 of 24 errors, versus 2 of 24 for digit 3). The confusion matrix is `[[22, 2], [3, 21]]`.
5. **Meaningful differences?** Not conclusively. One test sample is about 2.1 points and one validation sample about 2.6 points. The SVM made 1 test error and the VQC made 5. With one split and one seed, none of the differences can be called statistically significant.

## Limitations

- Classical simulator, not quantum hardware; simulator training time says nothing about hardware performance.
- Only four qubits and a small binary dataset.
- PCA keeps 53% of the variance, discarding much of the image before encoding.
- A single split and a single initialization per depth; no statistical significance.
- Only depth 3 was evaluated on the test set; no hyperparameter search for any model.
- The MLP scored 0.0 F1, so it gives little basis for comparison.

## Future work

- Repeat each depth over multiple seeds and report mean ± standard deviation.
- Report test metrics for every depth, using cross-validation for model selection.
- Study finite-shot measurements and simulated noise.
- Compare alternative encodings and entangling ansätze.
- Explore a QCNN or a larger computer-vision dataset.

## Reproducibility

Run `QVision.ipynb` (Colab or Jupyter) top to bottom. Install cell: `%pip -q install pennylane==0.45.1 scikit-learn matplotlib pandas ipywidgets`.

| Item | Value |
|---|---|
| Date run | _fill in_ |
| Runtime | Colab, CPU build of PyTorch; exact type _fill in_ |
| PennyLane / PyTorch | 0.45.1 / 2.14.1+cpu |
| scikit-learn / NumPy / pandas | _fill in_ |
| Seed / sample cap | 42 / 120 per class |
| Epochs / batch size / learning rate | 6 / 24 / 0.02 |
