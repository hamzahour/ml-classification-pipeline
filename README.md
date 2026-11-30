# Supervised Machine Learning Classification Pipeline

An end-to-end supervised Machine Learning workflow built in Python to classify tabular data using preprocessing, feature scaling, and comparative model evaluation.

## Pipeline Overview
1. **Data Exploration & Preprocessing**: Handling feature extraction and missing value checks using `Pandas` and `NumPy`.
2. **Train / Test Split**: Splitting dataset into 80% training and 20% testing subsets to prevent overfitting.
3. **Feature Normalization**: Standardizing numerical features with `StandardScaler`.
4. **Model Training & Comparison**: Training and comparing **Random Forest** and **Logistic Regression** classifiers via `Scikit-Learn`.
5. **Evaluation**: Measuring accuracy, precision, recall, F1-score, and visualizing results with a Confusion Matrix heatmap (`Seaborn` & `Matplotlib`).

## Tech Stack
- Python 3
- Scikit-Learn, Pandas, NumPy
- Matplotlib, Seaborn
- Jupyter Notebook / Kaggle
