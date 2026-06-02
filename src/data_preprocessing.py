"""
data_preprocessing.py

This script loads the raw customer metadata and support ticket logs,
performs necessary transformations, splits the data, and saves both
the processed datasets and the fitted transformers.
"""

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer


def load_data(raw_data_dir: str):
    """Loads raw structured and unstructured datasets."""
    metadata_path = os.path.join(raw_data_dir, "customer_metadata.csv")
    tickets_path = os.path.join(raw_data_dir, "support_tickets.csv")

    df_meta = pd.read_csv(metadata_path)
    df_tickets = pd.read_csv(tickets_path)

    return df_meta, df_tickets


def preprocess_text_data(df_tickets: pd.DataFrame) -> pd.DataFrame:
    """
    Groups support tickets by customer ID and joins them into a single string.
    This creates a clean 1-to-1 mapping for merging.
    """
    # Group by customer_id and concatenate all tickets with space
    df_text_grouped = (
        df_tickets.groupby("customer_id")["ticket_text"]
        .apply(lambda x: " ".join(x))
        .reset_index()
    )
    return df_text_grouped


def main():
    raw_data_dir = os.path.join("data", "raw")
    processed_data_dir = os.path.join("data", "processed")
    models_dir = "models"

    os.makedirs(processed_data_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    # 1. Load data
    print("Loading raw data...")
    df_meta, df_tickets = load_data(raw_data_dir)

    # 2. Process unstructured text and merge
    print("Merging structured and unstructured text data...")
    df_text_grouped = preprocess_text_data(df_tickets)

    # Left join to keep all metadata. Customers without tickets will get NaN values.
    df_merged = pd.merge(df_meta, df_text_grouped, on="customer_id", how="left")

    # Replace missing ticket text with empty string
    df_merged["ticket_text"] = df_merged["ticket_text"].fillna("")

    # 3. Define Features and Target
    X = df_merged.drop(columns=["churn"])
    y = df_merged["churn"]

    # 4. Train/Val/Test Split (70/15/15 ratio)
    # First split to get Train (70%) and a temporary set (30%)
    print("Splitting data into train, validation, and test sets...")
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, random_state=42, stratify=y
    )

    # Split the temporary set equally to get Val (15%) and Test (15%)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    # Keep customer_ids for reference, but exclude from training features
    train_ids = X_train["customer_id"]
    val_ids = X_val["customer_id"]
    test_ids = X_test["customer_id"]

    X_train = X_train.drop(columns=["customer_id"])
    X_val = X_val.drop(columns=["customer_id"])
    X_test = X_test.drop(columns=["customer_id"])

    # 5. Fit Transformers on Train set, then transform all sets
    print("Fitting and transforming numerical/categorical features...")

    # Numerical columns to scale
    num_cols = ["age", "tenure_months", "monthly_charges"]
    scaler = StandardScaler()

    X_train_num = scaler.fit_transform(X_train[num_cols])
    X_val_num = scaler.transform(X_val[num_cols])
    X_test_num = scaler.transform(X_test[num_cols])

    # Categorical columns to encode
    cat_cols = ["gender", "payment_method"]
    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")

    X_train_cat = encoder.fit_transform(X_train[cat_cols])
    X_val_cat = encoder.transform(X_val[cat_cols])
    X_test_cat = encoder.transform(X_test[cat_cols])

    # Text columns to vectorize (TF-IDF)
    print("Fitting and transforming text data with TF-IDF...")
    tfidf = TfidfVectorizer(max_features=50, stop_words="english")

    X_train_text = tfidf.fit_transform(X_train["ticket_text"]).toarray()
    X_val_text = tfidf.transform(X_val["ticket_text"]).toarray()
    X_test_text = tfidf.transform(X_test["ticket_text"]).toarray()

    # 6. Recombine all processed features into single numpy arrays
    X_train_processed = np.hstack([X_train_num, X_train_cat, X_train_text])
    X_val_processed = np.hstack([X_val_num, X_val_cat, X_val_text])
    X_test_processed = np.hstack([X_test_num, X_test_cat, X_test_text])

    # Get combined feature names for tracking
    encoded_cat_names = encoder.get_feature_names_out(cat_cols)
    tfidf_names = [f"text_{word}" for word in tfidf.get_feature_names_out()]
    feature_names = num_cols + list(encoded_cat_names) + tfidf_names

    # 7. Save the processed data arrays
    print("Saving processed datasets...")
    np.savez(
        os.path.join(processed_data_dir, "train_data.npz"),
        X=X_train_processed,
        y=y_train.values,
        ids=train_ids.values,
    )
    np.savez(
        os.path.join(processed_data_dir, "val_data.npz"),
        X=X_val_processed,
        y=y_val.values,
        ids=val_ids.values,
    )
    np.savez(
        os.path.join(processed_data_dir, "test_data.npz"),
        X=X_test_processed,
        y=y_test.values,
        ids=test_ids.values,
    )

    # Save feature names list for model interpretability later
    joblib.dump(feature_names, os.path.join(processed_data_dir, "feature_names.joblib"))

    # 8. Save the transformers for deployment usage
    print("Saving fitted transformers to models/...")
    joblib.dump(scaler, os.path.join(models_dir, "scaler.joblib"))
    joblib.dump(encoder, os.path.join(models_dir, "encoder.joblib"))
    joblib.dump(tfidf, os.path.join(models_dir, "tfidf.joblib"))

    print("Preprocessing completed successfully!")


if __name__ == "__main__":
    main()