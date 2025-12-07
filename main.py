import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.ensemble import RandomForestRegressor

# 1. Load Data
# Ensure train.csv is in the same directory or data/ folder
try:
    train_data = pd.read_csv('train.csv')
except FileNotFoundError:
    try:
        train_data = pd.read_csv('data/train.csv')
    except FileNotFoundError:
        print("Error: train.csv not found.")
        exit()

# 2. Data Cleaning
if 'Id' in train_data.columns:
    train_data = train_data.drop(['Id'], axis=1)

X_data = train_data.drop(['SalePrice'], axis=1)
y_data = train_data['SalePrice']

# Drop columns with missing values
X_data = X_data.dropna(axis=1, how='any')

# 3. Feature Engineering (Label Encoding)
encoder = LabelEncoder()
X_encoded = pd.DataFrame(X_data, columns=X_data.columns).apply(lambda col: encoder.fit_transform(col))

# 4. Feature Selection (SelectKBest, k=40)
kbest = SelectKBest(f_regression, k=40)
X_new = kbest.fit_transform(X_encoded, y_data)

# 5. Data Split (random_state=0)
X_train, X_test, y_train, y_test = train_test_split(X_new, y_data, train_size=0.7, test_size=0.3, random_state=0)

# 6. Define Models
models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(),
    "Lasso Regression": Lasso(),
    "Decision Tree": DecisionTreeRegressor(max_depth=35, random_state=0),
    "K-Nearest Neighbors (KNN)": KNeighborsRegressor(n_neighbors=2, weights='distance', algorithm='brute'),
    "Random Forest": RandomForestRegressor(n_estimators=100, max_depth=60, random_state=0)
}

# 7. Train and Evaluate
print(f"{'Model Name':<30} | {'R2 Score':<10} | {'Accuracy %'}")
print("-" * 55)

for name, model in models.items():
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    print(f"{name:<30} | {score:.4f}     | {score*100:.2f}%")
