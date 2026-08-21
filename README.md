# German Credit Risk Classification Pipeline

An end-to-end machine learning project evaluating multiple tree-based estimators and gradient boosting architectures to predict credit risk (**Good** vs. **Bad**) on the German Credit Dataset. 

This repository demonstrates iterative model experimentation, hyperparameter tuning via `GridSearchCV`, handling class imbalances, and analyzing performance trade-offs in financial risk detection.

---

## 📌 Project Overview

In credit risk assessment, misclassifying a high-risk borrower (false positive approval) carries a significantly higher financial penalty than turning away a low-risk applicant. This project focuses on optimizing classification models to detect default risk while maintaining robust model generalization.

### Key Objectives
* Build reproducible data preprocessing and feature encoding pipelines.
* Benchmark baseline tree models: **Decision Trees**, **Random Forests**, and **Extra Trees**.
* Fine-tune **XGBoost** gradient boosting models to maximize risk signal detection.
* Address class imbalance (~56% Good vs. 44% Bad) using cost-sensitive learning (`class_weight='balanced'`, `scale_pos_weight`).

---

## 📊 Dataset & Features

* **Dataset Size**: ~522 samples after cleaning.
* **Target Variable**: `Risk` (`1` = Good Credit Risk, `0` = Bad/Default Risk).
* **Feature Types**:
  * **Continuous**: `Age`, `Credit amount`, `Duration`.
  * **Categorical**: `Housing`, `Sex`, `Job`, `Purpose`, `Saving accounts`, `Checking account`.

---

## 🛠️ Model Benchmark & Results

| Model | Accuracy | Hyperparameter Strategy | Key Observation |
| :--- | :--- | :--- | :--- |
| **Random Forest** | **59.05%** | `max_depth: None`, `min_samples_split: 5`, `n_estimators: 100` | **Best Baseline**: Bagging effectively mitigated single-tree variance. |
| **Decision Tree** | **52.38%** | `max_depth: None`, `min_samples_leaf: 4`, `min_samples_split: 10` | Overfitted training noise due to unconstrained single-tree depth. |
| **Extra Trees** | **49.52%** | `max_depth: None`, `min_samples_leaf: 1`, `n_estimators: 200` | Struggled due to random threshold splits on label-encoded nominal features. |
| **XGBoost** | *In Progress* | `learning_rate: 0.01`, `n_estimators: 200`, `max_depth: 7` | Showed potential; requires expanded tree limit grid for full convergence. |

---

## 💡 Key Conclusions & Technical Insights

1. **Bagging Success**: Random Forest proved superior to single decision trees by averaging predictions across 100 trees, significantly reducing model variance on small tabular data.
2. **Encoding Bottlenecks**: Utilizing `LabelEncoder` on nominal variables (e.g., `Housing`, `Sex`) introduced artificial numeric ordering. Moving forward, `OneHotEncoder` via scikit-learn's `ColumnTransformer` is recommended to keep nominal splits uncorrupted.
3. **Class Weight Trade-offs**: Enabling `class_weight='balanced'` intentionally shifted decision boundaries to prioritize recall on high-risk applicants (Class 0), slightly lowering overall raw accuracy while protecting against financial default loss.
4. **Thread Resource Management**: Optimized `GridSearchCV` execution by pinning `n_jobs=1` on base estimators while letting `GridSearchCV(n_jobs=-1)` manage outer CPU allocations, preventing nested `joblib` thread contention.

---

tall numpy pandas scikit-learn xgboost matplotlib seaborn
