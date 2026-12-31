import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split


def load_csv(path):
    if not path or not isinstance(path, str):
        raise ValueError("File path sahi nahi hai. Ek valid string path do.")
    if not os.path.exists(path):
        raise FileNotFoundError(f"File nahi mili: '{path}'. Path dobara check karo.")
    if not path.endswith(".csv"):
        raise ValueError(f"Sirf .csv files supported hain, tumne diya: '{path}'")

    try:
        return pd.read_csv(path)
    except pd.errors.EmptyDataError:
        raise ValueError(f"'{path}' bilkul khali file hai.")
    except Exception as e:
        raise ValueError(f"CSV read karne mein problem aayi: {e}")


def check_inputs(df, target_col, test_size, iqr_factor):
    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input ek pandas DataFrame hona chahiye.")
    if df.empty or len(df) < 5:
        raise ValueError(f"Data bahut kam hai ({len(df)} rows). Kam se kam 5 rows chahiye.")
    if target_col not in df.columns:
        raise ValueError(f"'{target_col}' column nahi mila. Available columns: {list(df.columns)}")
    if df[target_col].isna().all():
        raise ValueError(f"Target column '{target_col}' mein saari values missing hain.")
    if not (0 < test_size < 1):
        raise ValueError(f"test_size={test_size} galat hai. Ye 0 aur 1 ke beech hona chahiye (jaise 0.2).")
    if iqr_factor <= 0:
        raise ValueError("iqr_factor 0 se bada hona chahiye.")


def fill_missing(df, target_col):
    # jahan target hi missing hai, wo rows drop kar dete hain
    df = df.dropna(subset=[target_col]).copy()

    for col in df.columns:
        if col == target_col or not df[col].isna().any():
            continue

        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            top_val = df[col].mode()
            fill_val = top_val[0] if len(top_val) > 0 else "Unknown"
            df[col] = df[col].fillna(fill_val)

    return df


def remove_outliers(df, target_col, factor=1.5):
    df = df.copy()
    num_cols = df.select_dtypes(include=[np.number]).columns.drop(target_col, errors="ignore")

    keep_mask = pd.Series(True, index=df.index)
    for col in num_cols:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue

        low = q1 - factor * iqr
        high = q3 + factor * iqr
        keep_mask &= df[col].between(low, high) | df[col].isna()

    dropped = (~keep_mask).sum()
    if dropped > 0:
        print(f"Removed {dropped} outlier row(s).")

    cleaned = df[keep_mask].reset_index(drop=True)
    if len(cleaned) < 2:
        raise ValueError("Outliers hatane ke baad 2 se bhi kam rows bachi hain. iqr_factor badha kar dekho.")

    return cleaned


def encode_features(df, target_col):
    cat_cols = df.select_dtypes(include=["object", "str", "category"]).columns.drop(target_col, errors="ignore")
    if len(cat_cols) == 0:
        return df

    print(f"Encoding columns: {list(cat_cols)}")
    return pd.get_dummies(df, columns=list(cat_cols), drop_first=True, dtype=int)


def run_preprocessing(df, target_col, test_size=0.2, iqr_factor=1.5, seed=42):
    check_inputs(df, target_col, test_size, iqr_factor)

    df = fill_missing(df, target_col)
    df = remove_outliers(df, target_col, factor=iqr_factor)
    df = encode_features(df, target_col)

    X = df.drop(columns=[target_col])
    y = df[target_col]

    return train_test_split(X, y, test_size=test_size, random_state=seed)


if __name__ == "__main__":
    # testing ke liye chhota sample data (ek outlier aur kuch missing values ke saath)
    data = pd.DataFrame({
        "age": [25, 32, 47, 51, 23, 36, 42, 29, 38, 45],
        "income": [50000, 62000, 80000, 75000, 48000, 999999, 71000, np.nan, 64000, 78000],
        "city": ["Austin", "Seattle", "Austin", "Boston", "Seattle", "Austin", "Boston", "Seattle", None, "Austin"],
        "purchased": [0, 1, 1, 0, 0, 1, 1, 0, 1, 1],
    })

    print("1) Valid run test:")
    try:
        X_train, X_test, y_train, y_test = run_preprocessing(data, target_col="purchased")
        print(f"Train: {X_train.shape}, Test: {X_test.shape}")
        print(X_train.head())
    except Exception as err:
        print("Error:", err)

    print("\n2) Invalid input test:")
    try:
        run_preprocessing(data, target_col="wrong_col", test_size=1.5)
    except Exception as err:
        print("Error:", err)