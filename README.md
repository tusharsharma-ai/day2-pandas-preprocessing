# Day 2: Pandas Data Pre-processing (Level 2)

A modular Python script for preparing tabular training data with built-in input validation.

## Features
- **Input Validation:** Checks file paths, DataFrame structure, target column existence, dataset size, and split ratios—raising clear, actionable error messages when inputs are invalid.
- **Missing Value Handling:** Drops rows with missing targets; imputes numeric features with the median and categorical features with the mode.
- **Outlier Cleaning:** Removes numeric feature outliers using the Interquartile Range (IQR) method.
- **Categorical Encoding:** Applies one-hot encoding (`pd.get_dummies`) with `drop_first=True` to avoid multicollinearity.
- **Dataset Splitting:** Splits cleaned features and target into training and test sets.

## Setup
```bash
pip install -r requirements.txt
