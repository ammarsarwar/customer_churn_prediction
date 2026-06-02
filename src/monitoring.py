"""
monitoring.py

This script simulates production monitoring. It checks incoming data batches
for data drift using statistical tests and evaluates performance decay,
triggering an automated retraining pipeline if thresholds are crossed.
"""

import os
import subprocess
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
import joblib
from sklearn.metrics import f1_score


def generate_production_data(drift: bool = False) -> pd.DataFrame:
    """Simulates a batch of new customer data collected over the last month."""
    np.random.seed(101)  # Different seed to represent new customers
    num_customers = 200

    ages = np.random.randint(18, 70, size=num_customers)
    genders = np.random.choice(["Male", "Female", "Other"], size=num_customers)
    tenure_months = np.random.randint(1, 60, size=num_customers)

    # Simulate price hike to induce drift
    if drift:
        # Shift prices up significantly
        monthly_charges = np.round(np.random.uniform(60.0, 150.0, size=num_customers), 2)
    else:
        monthly_charges = np.round(np.random.uniform(10.0, 120.0, size=num_customers), 2)

    payment_methods = np.random.choice(
        ["Credit Card", "Bank Transfer", "Electronic Check"], size=num_customers
    )

    # Calculate actual churn labels (ground truth)
    churn_prob = 1 / (1 + np.exp(-(monthly_charges / 50.0 - tenure_months / 12.0)))
    churn_prob = np.clip(churn_prob + np.random.normal(0, 0.1, size=num_customers), 0, 1)
    churn = (churn_prob > 0.5).astype(int)

    # Let's assume these customers didn't submit support tickets for simplicity
    return pd.DataFrame({
        "age": ages,
        "gender": genders,
        "tenure_months": tenure_months,
        "monthly_charges": monthly_charges,
        "payment_method": payment_methods,
        "ticket_text": "",
        "churn": churn
    })


def detect_data_drift(reference_data: pd.Series, production_data: pd.Series) -> bool:
    """
    Applies the Kolmogorov-Smirnov test to check if the production feature
    distribution differs significantly from the reference training distribution.
    """
    # Null Hypothesis: The samples are drawn from the same distribution.
    # If p-value is less than 0.05, we reject the null hypothesis (Drift Detected).
    stat, p_value = ks_2samp(reference_data, production_data)
    return p_value < 0.05


def trigger_retraining():
    """Programmatically runs the preprocessing and training scripts."""
    print("\n[ALERT] Triggering automated model retraining pipeline...")
    
    # Run preprocessing script
    print("Executing: python src/data_preprocessing.py")
    subprocess.run(["python", "src/data_preprocessing.py"], check=True)

    # Run model training script
    print("Executing: python src/model_training.py")
    subprocess.run(["python", "src/model_training.py"], check=True)
    
    print("[SUCCESS] Model successfully retrained and redeployed locally.")


def evaluate_batch(batch_name: str, df_prod: pd.DataFrame, df_train_ref: pd.DataFrame, threshold: float = 0.70):
    """Monitors drift and performance of a specific production data batch."""
    print(f"\n================ MONITORING REPORT: {batch_name} ================")

    # 1. Load pipeline artifacts
    scaler = joblib.load(os.path.join("models", "scaler.joblib"))
    encoder = joblib.load(os.path.join("models", "encoder.joblib"))
    tfidf = joblib.load(os.path.join("models", "tfidf.joblib"))
    model = joblib.load(os.path.join("models", "best_model.joblib"))

    # 2. Check for Data Drift (on numerical column: monthly_charges)
    drift_detected = detect_data_drift(df_train_ref["monthly_charges"], df_prod["monthly_charges"])
    print(f"Data Drift Detected (monthly_charges): {drift_detected}")

    # 3. Compute predictions to monitor Performance Decay
    # Transform production batch
    scaled_num = scaler.transform(df_prod[["age", "tenure_months", "monthly_charges"]])
    encoded_cat = encoder.transform(df_prod[["gender", "payment_method"]])
    vectorized_text = tfidf.transform(df_prod["ticket_text"]).toarray()
    
    features = np.hstack([scaled_num, encoded_cat, vectorized_text])
    
    # Run model
    preds = model.predict(features)
    y_true = df_prod["churn"].values

    # Calculate validation metric
    f1 = f1_score(y_true, preds)
    print(f"Current Batch F1-Score: {f1:.4f} (Target Minimum: {threshold:.2f})")

    # 4. Trigger logic
    if drift_detected or f1 < threshold:
        print("\nReason for action:")
        if drift_detected:
            print("- High data drift detected on features.")
        if f1 < threshold:
            print(f"- Performance drop: F1 ({f1:.4f}) dropped below threshold ({threshold:.2f}).")
        
        trigger_retraining()
    else:
        print("\n[STATUS] Model performing normally. No action required.")


def main():
    # Load original training reference data for distribution baseline comparison
    # We load raw data since we want to check drift before scaling
    df_train_ref = pd.read_csv(os.path.join("data", "raw", "customer_metadata.csv"))

    # Simulate Batch A: Stable Production Period (No price hikes)
    df_batch_a = generate_production_data(drift=False)
    evaluate_batch("BATCH A (Stable Period)", df_batch_a, df_train_ref)

    # Simulate Batch B: Altered Production Period (Sudden Price Hike)
    df_batch_b = generate_production_data(drift=True)
    evaluate_batch("BATCH B (Drifted Period)", df_batch_b, df_train_ref)


if __name__ == "__main__":
    main()