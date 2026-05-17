<h1 align="center">🏈 NFL Draft Prediction Pipeline</h1>

<div align="center">
  <img src="https://img.shields.io/badge/Public_LB_Score-0.85583-brightgreen?style=for-the-badge&logo=kaggle" alt="Score Badge">
  <img src="https://img.shields.io/badge/Machine_Learning-Pure_ML-blue?style=for-the-badge" alt="Pure ML Badge">
  <img src="https://img.shields.io/badge/Status-Completed-success?style=for-the-badge" alt="Status">
</div>

<br>

## 📌 Project Overview
This repository contains a highly optimized, end-to-end Machine Learning pipeline designed to predict whether a college football player will be drafted into the NFL based on their physical attributes, combine drill results, and historical statistics. 

The primary goal of this project was to achieve a top-tier leaderboard score using **strictly Pure Machine Learning** (Zero Data Leakage), overcoming the challenge of a highly noisy, low-signal dataset.

## 🚀 The ML Architecture
To combat the significant "noise" and human-bias inherent in NFL draft decisions, complex models (like deep XGBoost) tended to overfit. This solution implements an **Orthogonal Master Blend** that combines two fundamentally different modeling architectures to maximize generalization:

### 🌲 Model A: The Tree Ensemble (Variance Reduction)
- Combines **XGBoost, LightGBM, and CatBoost**.
- Implements **Seed Averaging**: Models are trained across 3 distinct random seeds (totaling 24 models via 5-Fold CV) to completely smooth out training variance.
- Focuses on capturing non-linear interactions between physical traits (e.g., Weight vs. Sprint Speed).

### 📐 Model B: The Quantile Ridge Classifier (Noise Resistance)
- **The Core Champion:** Linear models handle noisy tabular data exceptionally well if regularized properly.
- **Gaussian Transformation:** A `QuantileTransformer` is applied to force every single numerical feature into a perfect normal distribution (Bell Curve).
- **50-Fold Robustness:** A `Ridge Classifier` is trained across 50 validation folds (10 splits x 5 repeats), ignoring the noise through strict L2 penalty and capturing the purest signal.

### 🏆 The Master Blend
The predictions from Model A and Model B are mathematically combined via weighted rank averaging **(65% Quantile Ridge + 35% Trees)**. Because their algorithms draw decision boundaries in fundamentally different ways, their errors are uncorrelated, resulting in a massive boost to the final AUC score.

## 📂 Repository Structure
* `NFL_Draft_End_to_End_Master.ipynb`: The ultimate, self-contained Jupyter Notebook that runs the entire pipeline from data processing to the final blend.
* `nfl_draft_v*.py`: The iterative python scripts tracking the evolution of the models from simple baselines (V2) to the advanced Quantile Ridge architectures (V19).
* `github_commit_guide.md`: A step-by-step history of the project's evolution and commit logic.

## 🛠️ Tech Stack
- **Languages:** Python
- **Libraries:** Scikit-Learn, XGBoost, LightGBM, CatBoost, Pandas, NumPy, SciPy.
- **Techniques:** Quantile Transformation, Target Encoding, PCA, KMeans Clustering, Repeated Stratified K-Fold CV, Rank Averaging.

## 💡 How to Run
Simply open the `NFL_Draft_End_to_End_Master.ipynb` notebook, ensure the raw `train.csv` and `test.csv` are in an `input/` directory, and run all cells. The notebook is 100% self-contained and will generate the final submission automatically.
