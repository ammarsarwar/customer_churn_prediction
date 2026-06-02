"""
model_training.py

This script loads preprocessed train, validation, and test datasets,
trains a Random Forest classifier, tunes hyperparameters using GridSearchCV,
evaluates the model, and saves the final trained model artifact.
"""

import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix


def load_processed_data(processed_dir: str):
    """Loads the preprocessed numpy archives."""
    train = np.load(os.path.join(processed_dir, "train_data.npz"))
    val = np.load(os.path.join(processed_dir, "val_data.npz"))
    test = np.load(os.path.join(processed_dir, "test_data.npz"))

    return (
        train["X"],
        train["y"],
        val["X"],
        val["y"],
        test["X"],
        test["y"],
    )


def print_feature_importance(model, feature_names, top_n=10):
    """Prints the top N most important features determined by the model."""
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]

    print(f"\n--- Top {top_n} Most Important Features ---")
    for i in range(min(top_n, len(feature_names))):
        idx = indices[i]
        print(f"{i + 1}. {feature_names[idx]}: {importances[idx]:.4f}")


def main():
    processed_dir = os.path.join("data", "processed")
    models_dir = "models"

    # 1. Load data
    print("Loading processed data splits...")
    X_train, y_train, X_val, y_val, X_test, y_test = load_processed_data(
        processed_dir
    )
    feature_names = joblib.load(
        os.path.join(processed_dir, "feature_names.joblib")
    )

    print(f"Training shape: {X_train.shape}")
    print(f"Validation shape: {X_val.shape}")
    print(f"Test shape: {X_test.shape}")

    # 2. Set up Hyperparameter Tuning (Grid Search)
    # We will search over different values for tree count and depth.
    print("Configuring hyperparameter grid...")
    rf = RandomForestClassifier(random_state=42, class_weight="balanced")

    param_grid = {
        "n_estimators": [50, 100, 150],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10],
    }

    # We optimize for 'f1' because churn is typically an imbalanced target.
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=3,
        scoring="f1",
        n_jobs=-1,
        verbose=1,
    )

    # 3. Fit Model on Training Data
    print("Running Grid Search to find best parameters...")
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print(f"\nBest Parameters Found: {grid_search.best_params_}")

    # 4. Evaluate on Validation Set (Internal tuning evaluation)
    print("\nEvaluating on Validation Set...")
    val_preds = best_model.predict(X_val)
    val_probs = best_model.predict_proba(X_val)[:, 1]

    print("\n--- Validation Classification Report ---")
    print(classification_report(y_val, val_preds))
    print(f"Validation ROC-AUC Score: {roc_auc_score(y_val, val_probs):.4f}")

    # 5. Final Evaluation on Holdout Test Set (Unbiased assessment)
    print("\nEvaluating on Unseen Test Set...")
    test_preds = best_model.predict(X_test)
    test_probs = best_model.predict_proba(X_test)[:, 1]

    print("\n--- Test Classification Report ---")
    print(classification_report(y_test, test_preds))
    print(f"Test ROC-AUC Score: {roc_auc_score(y_test, test_probs):.4f}")

    print("\n--- Test Confusion Matrix ---")
    print(confusion_matrix(y_test, test_preds))

    # 6. Analyze Feature Importance
    print_feature_importance(best_model, feature_names)

    # 7. Save the best model artifact
    model_output_path = os.path.join(models_dir, "best_model.joblib")
    print(f"\nSaving best model to: {model_output_path}")
    joblib.dump(best_model, model_output_path)

    print("Model training pipeline completed successfully!")


if __name__ == "__main__":
    main()