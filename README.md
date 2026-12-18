# Fashion-MNIST Image Classification with CNN

**Student:** Siyun Yu (<2025015034>)
**Course:** Machine Learning – Final Project

## Overview
This project reproduces the scikit-learn baselines from the Fashion-MNIST paper
and extends them with a convolutional neural network (CNN). The final CNN
reaches **92.98% test accuracy**, compared with 87.46% for the best reproduced
baseline and 89.7% for the paper's best model.

## Paper
Xiao, H., Rasul, K., & Vollgraf, R. (2017). *Fashion-MNIST: a Novel Image Dataset
for Benchmarking Machine Learning Algorithms.* arXiv:1708.07747.
https://arxiv.org/abs/1708.07747

## Dataset
- Source: https://github.com/zalandoresearch/fashion-mnist (MIT License)
- 70,000 grayscale 28×28 images, 10 balanced classes
- **Access:** downloaded automatically by `tensorflow.keras.datasets.fashion_mnist`.
  No manual download is needed, and no data is stored in this repository.
- **Split:** original 60k training set → 50k train / 10k validation
  (stratified, seed 42). The official 10k test set is used only for final evaluation.

## Project Structure
```
├── notebooks/
│   ├── 01_eda.ipynb          # Exploratory data analysis
│   ├── 02_baseline.ipynb     # Reproduction of paper baselines
│   └── 03_cnn.ipynb          # CNN experiments + final test evaluation
├── src/
│   └── data.py               # Shared loading, scaling and train/val/test split
├── results/                  # Figures and result tables
├── paper_notes.md
├── requirements.txt
└── README.md
```

## How to Run
```bash
python3 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
Run the notebooks in order (01 → 02 → 03). Tested on macOS, Python 3.13, CPU only.

## Results
### Baseline reproduction (test accuracy)
| Model | Paper | Ours |
|---|---|---|
| LogisticRegression | 0.842 | 0.8445 |
| RandomForest | 0.873 | 0.8735 |
| MLPClassifier | 0.871 | 0.8746 |

### CNN experiments (validation accuracy)
| Version | Change | Val acc |
|---|---|---|
| v1 | Basic CNN | 0.9073 |
| v2 | + Dropout | 0.9197 |
| **v3** | + BatchNorm, deeper | **0.9403** |
| v4 | v3 + data augmentation | 0.9293 |

### Final model (test set)
**CNN v3: 0.9298 test accuracy.** Shirt is the hardest class (F1 = 0.79).
See `results/` for the confusion matrix, learning curves and other figures.

## Acknowledgements
- Dataset and baseline benchmark: Zalando Research.
- Libraries: TensorFlow/Keras, scikit-learn, pandas, matplotlib.
- AI assistance: Claude (Anthropic) was used for step-by-step guidance and code
  suggestions. All experiments were run by the author, and all reported results
  come from the code in this repository.