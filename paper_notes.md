# Paper Notes

**Title:** Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms
**Authors:** Han Xiao, Kashif Rasul, Roland Vollgraf
**Year:** 2017
**Link:** https://arxiv.org/abs/1708.07747

## 1. Why a new dataset?
MNIST is too easy for modern models (>99.7% accuracy) and no longer represents
modern CV tasks. Fashion-MNIST is designed as a harder, drop-in replacement
with the same image size, format, and train/test split.

## 2. How were images created?
Zalando product photos were processed in 7 steps: convert to PNG → trim borders
→ resize longest edge to 28 → sharpen → pad shorter edge to 28 and center
→ invert intensities → convert to 8-bit grayscale.

## 3. Classes & samples per class
70,000 grayscale 28×28 images, 10 classes × 7,000 each.
Train: 60,000 / Test: 10,000.
Classes: T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt,
Sneaker, Bag, Ankle boot.

## 4. Benchmark models
scikit-learn classifiers with various hyperparameters (no deep learning).
Each run 5 times with shuffled training data; mean test accuracy reported.

## 5. Best model & accuracy (Fashion-MNIST test)
| Model | Settings | Accuracy |
|---|---|---|
| SVC (best) | C=10, kernel=rbf | 0.897 |
| RandomForest | n_estimators=100, criterion=entropy, max_depth=100 | 0.873 |
| MLPClassifier | activation=relu, hidden_layer_sizes=[100] | 0.871 |
| LogisticRegression | C=1, multi_class=ovr, penalty=l1 | 0.842 |

## 6. Limitations
- Only classical ML models were benchmarked; no CNNs, which are the
  standard approach for image data.
- Images are small, grayscale, and centered, so they are simpler
  than real-world product photos.