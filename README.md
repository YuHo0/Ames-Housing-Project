# Ames House Price Prediction Benchmark 🏡

This repository contains the final project focusing on applying various machine learning algorithms to accurately predict house sale prices using the Ames Housing dataset. The project establishes a performance benchmark by comparing different regression models.

## Project Overview

The project follows a standard machine learning workflow: data loading, preprocessing, feature selection, and model training. We evaluate the predictive power of several fundamental regression algorithms.

### 🛠 Technology Stack

* **Language:** Python 3.x
* **Core Libraries:** Pandas, NumPy
* **Machine Learning:** Scikit-learn (`sklearn`)
* **Models Explored:** Linear Regression, Ridge Regression, Lasso Regression, K-Nearest Neighbors (KNN), Decision Tree, Random Forest.

### 🔑 Key Methodologies

1.  **Data Cleaning:** The initial dataset was cleaned by **dropping all columns that contained any missing (`NaN`) values**, ensuring a complete dataset for training without imputation.
2.  **Feature Engineering:** All features (including numerical ones) were processed using **`LabelEncoder`** to normalize the input format for model compatibility.
3.  **Feature Selection:** The **`SelectKBest`** method, utilizing the $f_{regression}$ scoring function, was applied to select the **top 40 features** that exhibit the strongest statistical relationship with the target variable (`SalePrice`).
4.  **Data Split:** The processed dataset was split into **70% for training** and **30% for testing** (`random_state=0` was used for reproducibility).

### 📊 Model Performance Benchmarking

The models were evaluated based on the **$R^2$ Score** (Coefficient of Determination) on the testing set. The results are sorted by performance below:

| Model | Model Type | $R^2$ Score (Test Set) | Accuracy (%) |
| :--- | :--- | :--- | :--- |
| **Random Forest** 🏆 | Ensemble (Bagging) | **0.8732** | **87.32%** |
| **Ridge Regression** | Linear (L2 Regularization) | 0.8123 | 81.23% |
| **Lasso Regression** | Linear (L1 Regularization) | 0.8123 | 81.23% |
| **Linear Regression** | Baseline Linear Model | 0.8123 | 81.23% |
| **Decision Tree** | Non-linear (Tree-based) | 0.7601 | 76.01% |
| **K-Nearest Neighbors** | Instance-based | 0.7249 | 72.49% |

### 💡 Key Findings

* **Random Forest** outperformed all other models with an $R^2$ score of **0.873**, demonstrating the power of ensemble methods in handling complex, non-linear relationships in housing data.
* **Linear Models** (Linear, Ridge, Lasso) showed consistent performance (~0.812), suggesting a strong linear component in the selected features.
* **KNN** had the lowest performance in this benchmark, likely due to the high dimensionality (40 features) which can impact distance-based algorithms ("curse of dimensionality").

### 📂 Repository Structure

| File/Folder | Content |
| :--- | :--- |
| `data/` | Contains the raw input data (`train.csv`). |
| `src/` | Contains Python source code files for each model. |
| `README.md` | Project documentation and benchmark results. |
