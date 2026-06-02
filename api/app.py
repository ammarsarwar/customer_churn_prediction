"""
app.py

A FastAPI application that serves the customer churn prediction model.
It accepts raw JSON inputs, applies the saved preprocessing pipeline,
and returns the model's prediction.
"""

import os
import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

# Initialize the FastAPI app
app = FastAPI(
    title="Customer Churn Prediction API",
    description="This API evaluates subscriber churn risk based on account profile and support ticket text.",
    version="1.0.0"
)

# Global variables to hold our model and pipeline artifacts in memory
MODEL_PATH = "models"
scaler = None
encoder = None
tfidf = None
model = None


@app.on_event("startup")
def load_artifacts():
    """Loads all saved pipeline components and the trained model on startup."""
    global scaler, encoder, tfidf, model
    try:
        scaler = joblib.load(os.path.join(MODEL_PATH, "scaler.joblib"))
        encoder = joblib.load(os.path.join(MODEL_PATH, "encoder.joblib"))
        tfidf = joblib.load(os.path.join(MODEL_PATH, "tfidf.joblib"))
        model = joblib.load(os.path.join(MODEL_PATH, "best_model.joblib"))
        print("All model artifacts and preprocessing components loaded successfully.")
    except Exception as e:
        print(f"Failed to load model artifacts: {e}")
        raise RuntimeError("Model files missing or corrupt.")


# Define the expected request body structure
class CustomerRequest(BaseModel):
    age: int = Field(..., example=34, description="Customer age")
    gender: str = Field(..., example="Female", description="Gender of the customer")
    tenure_months: int = Field(..., example=12, description="Months active as subscriber")
    monthly_charges: float = Field(..., example=64.50, description="Monthly charges amount")
    payment_method: str = Field(..., example="Credit Card", description="Method used for payment")
    ticket_text: str = Field(default="", example="buffering issue with video streaming", description="Support ticket log text")


# Define the structured response format
class PredictionResponse(BaseModel):
    churn_prediction: int
    churn_probability: float
    status: str


@app.get("/")
def read_root():
    """Utility root endpoint to check API availability."""
    return {"status": "healthy", "service": "Customer Churn Prediction Service"}


@app.post("/predict", response_model=PredictionResponse)
def predict_churn(payload: CustomerRequest):
    """
    Accepts raw customer attributes and support ticket text,
    preprocesses the data, and returns the model predictions.
    """
    # Verify artifacts are loaded
    if None in (scaler, encoder, tfidf, model):
        raise HTTPException(status_code=500, detail="Model assets not ready.")

    try:
        # 1. Transform numerical values
        # Inputs must be scaled exactly like training data (fit on training, transformed here)
        raw_num = np.array([[payload.age, payload.tenure_months, payload.monthly_charges]])
        scaled_num = scaler.transform(raw_num)

        # 2. Transform categorical values
        # Dataframe conversion helps match expected columns if training used dataframes
        df_cat = pd.DataFrame([{"gender": payload.gender, "payment_method": payload.payment_method}])
        encoded_cat = encoder.transform(df_cat)

        # 3. Transform unstructured text log (TF-IDF)
        vectorized_text = tfidf.transform([payload.ticket_text]).toarray()

        # 4. Merge all features horizontally (identical structure to training array)
        processed_features = np.hstack([scaled_num, encoded_cat, vectorized_text])

        # 5. Execute model inference
        prediction = int(model.predict(processed_features)[0])
        probability = float(model.predict_proba(processed_features)[0][1])

        # 6. Apply simple threshold log for business context
        status = "High risk of cancellation. Action recommended." if prediction == 1 else "Low risk. Monitor periodically."

        return PredictionResponse(
            churn_prediction=prediction,
            churn_probability=round(probability, 4),
            status=status
        )

    except ValueError as val_err:
        # Handles errors like unknown categorical variables if standard handling fails
        raise HTTPException(status_code=400, detail=f"Data formatting mismatch: {str(val_err)}")
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Inference pipeline failed: {str(err)}")