# Single-Layer Neural Network vs. Multilayer Perceptron (MLP) on Spatial California Housing Data

> **Coursework Disclaimer:** This repository archives a Group 7 course assignment for *Statistical Machine Learning* (Class B), Department of Statistics, Institut Teknologi Sepuluh Nopember (ITS). It is a student academic portfolio project and not an official publication or repository of ITS.

## Overview

This project compares linear and non-linear decision boundaries between a **Single-Layer Neural Network** (baseline) and a tuned **Multilayer Perceptron (MLP)** on a modified binary classification version of the California Housing dataset containing only geographic coordinates (**Longitude** and **Latitude**).

- **Course:** Statistical Machine Learning — Class B (Group 7)
- **Lecturers:** Tintrim Dwi Ary Widhianingsih, S.Si., M.Stat., Ph.D. & Novri Suhermi, S.Si., M.Sc.
- **Notebook (Google Colab):** [Open `Olah Data.ipynb` in Colab](https://colab.research.google.com/drive/1qMSglEMcKZdHkWZGwhJ9r7ai1P7s8x-X)

## Dataset & Preprocessing

- **Raw records:** `20,640` rows (`8,050` exact duplicates removed → **`12,590` unique observations**, `0` missing values)
- **Features:**
  - `x1` (`Longitude`): range `-124.35` to `-114.31` (mean `-119.68`, SD `2.04`)
  - `x2` (`Latitude`): range `32.54` to `41.95` (mean `35.90`, SD `2.22`)
- **Binary Target (`y`):**
  - Class `0`: `7,871` observations (`62.52%`, widespread across California)
  - Class `1`: `4,719` observations (`37.48%`, narrow curved band following the coastline)
- **Leakage-free Pipeline:** Stratified `80/20` train–test split (`10,072` train / `2,518` test, `random_state = 42`) applied **after** deduplication. `StandardScaler` was fit strictly on the training set before transforming the test set.
- **Spatial Validation Caveat:** Random splitting on geographic coordinates can yield optimistic metrics due to spatial autocorrelation (Yoo & Koo, 2025); this study focuses specifically on contrasting linear vs. non-linear decision boundaries.

## Modeling & Hyperparameter Tuning

All models were built with `MLPClassifier` (`scikit-learn`, `solver = "adam"`, `random_state = 42`):

1. **Baseline — Single-Layer NN:** `hidden_layer_sizes = ()`, `activation = "logistic"`, `max_iter = 500`
   - Explicit linear combination: `z = -0.8565 - 2.4292·x1 - 3.4542·x2` (threshold `0.5`)
   - Test accuracy: `81.06%` (`3.82 s`)
2. **Initial MLP:** `hidden_layer_sizes = (100,)`, `activation = "relu"`, `max_iter = 500`
   - Test accuracy: `91.58%` (`+10.52 pp` vs. baseline, `24.83 s`, triggered `ConvergenceWarning`)
3. **Grid Search Optimization (3-Fold CV, `8 × 3 = 24` fits):**
   - `hidden_layer_sizes`: `(50,)`, `(100,)`, `(50, 50)`, `(100, 50)`
   - `alpha` (L2 regularization): `0.0001`, `0.001`
   - `early_stopping = True`, `max_iter = 1000`
   - **Best Configuration:** **`(100, 50)`**, `activation = "relu"`, `alpha = 0.0001`, `early_stopping = True`

## Test Set Results (Macro-Average)

| Metric | Single-Layer NN | Best MLP `(100, 50)` | Gain |
| --- | ---: | ---: | ---: |
| Accuracy | 81.06% | **92.02%** | +10.96 pp |
| Precision (Macro) | 79.76% | **91.26%** | +11.50 pp |
| Recall (Macro) | 79.99% | **91.90%** | +11.91 pp |
| F1-score (Macro) | 79.87% | **91.55%** | +11.68 pp |

The tuned `MLP (100, 50)` replaces the baseline's rigid linear separator with a smooth non-linear contour aligned to the curved coastal band of Class `1`.

## Repository Structure

```
├── notebooks/   # Python modeling & visualization notebook (.ipynb)
├── slides/      # Presentation deck (PDF)
└── report/      # Full technical report (PDF)
```

## Data Availability

The modified dataset (`classification_3_california.csv`) is intentionally omitted from this public repository to keep the archive focused on code, methodology, and findings. Dataset dimensions, summary statistics, and preprocessing steps are documented above and in the report.

## Team — Kelompok 7

- **Evriza Ramadhan Maulana** — [LinkedIn](https://www.linkedin.com/in/evriza-ramadhan-maulana) · [GitHub](https://github.com/Adhonevriza)
- **Athallah Rafi Nurdiyanto** — [LinkedIn](https://www.linkedin.com/in/athallah-rafi-nurdiyanto/)
- **Akbar Kurnia Habibi** — [LinkedIn](https://www.linkedin.com/in/akbar-kurnia-habibi-7aa778338/)
- **Wira Windraya Bayanaka** — [LinkedIn](https://www.linkedin.com/in/wira-windraya-bayanaka-243391327/)
- **Donni Sondang Siagian Pardosi** — [LinkedIn](https://www.linkedin.com/in/donnisondang/)
- **Luthfi Adiyatma** — [LinkedIn](https://www.linkedin.com/in/luthfiadiyatma/)

## References

- Holzmüller, D., Grinsztajn, L., & Steinwart, I. (2024). Better by default: Strong pre-tuned MLPs and boosted trees on tabular data. *Advances in Neural Information Processing Systems*, 37. [DOI](https://doi.org/10.52202/079017-0837)
- Petkovski, I. (2025). Optimizing multilayer perceptron neural network hyperparameters. *Journal of Process Management and New Technologies*, 13(1–2), 81–101. [DOI](https://doi.org/10.5937/jpmnt13-58965)
- Stock, A. (2025). Choosing blocks for spatial cross-validation: Lessons from a marine remote sensing case study. *Frontiers in Remote Sensing*, 6, Article 1531097. [DOI](https://doi.org/10.3389/frsen.2025.1531097)
- Yoo, M., & Koo, H. (2025). Exploring the impact of spatial autocorrelation on optimistic bias in cross-validation and assessing the effectiveness of spatial cross-validation. *Cartography and Geographic Information Science*, 52(5), 596–609. [DOI](https://doi.org/10.1080/15230406.2024.2422593)
