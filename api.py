
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field


# ==========================================================
# 1. PROJECT PATHS
# ==========================================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "Model" / "churn_model.pkl"
THRESHOLD_PATH = BASE_DIR / "Model" / "churn_threshold.pkl"


# ==========================================================
# 2. LOAD EXISTING MODEL AND THRESHOLD
# ==========================================================

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not THRESHOLD_PATH.exists():
    raise FileNotFoundError(f"Threshold not found: {THRESHOLD_PATH}")

model = joblib.load(MODEL_PATH)
saved_threshold = joblib.load(THRESHOLD_PATH)

if isinstance(saved_threshold, dict):
    threshold = saved_threshold.get(
        "threshold",
        saved_threshold.get("best_threshold", 0.5)
    )
else:
    threshold = saved_threshold

threshold = float(np.asarray(threshold).item())

if not 0 <= threshold <= 1:
    raise ValueError("Saved threshold must be between 0 and 1.")


# ==========================================================
# 3. FASTAPI APPLICATION
# ==========================================================

app = FastAPI(
    title="ChurnIQ API",
    description="Customer churn prediction using the existing trained ML model.",
    version="1.0.0"
)

# Development configuration.
# We will restrict this to your Vercel domain later.

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)


# ==========================================================
# 4. CUSTOMER INPUT SCHEMA
# ==========================================================

class CustomerData(BaseModel):

    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str

    tenure: int = Field(ge=0)

    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str

    Contract: str
    PaperlessBilling: str
    PaymentMethod: str

    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# ==========================================================
# 5. HEALTH CHECK
# ==========================================================

@app.get("/")
def home():

    return {
        "message": "Welcome to ChurnIQ API",
        "status": "running",
        "model_loaded": True
    }


@app.get("/health")
def health():

    return {
        "status": "healthy",
        "model_loaded": True,
        "threshold": threshold
    }


# ==========================================================
# 6. CUSTOMER CHURN PREDICTION
# ==========================================================

@app.post("/predict")
def predict_churn(customer: CustomerData):

    try:

        # Preserve the original 19 feature names and order.

        customer_df = pd.DataFrame(
            [customer.model_dump()],
            columns=[
                "gender",
                "SeniorCitizen",
                "Partner",
                "Dependents",
                "tenure",
                "PhoneService",
                "MultipleLines",
                "InternetService",
                "OnlineSecurity",
                "OnlineBackup",
                "DeviceProtection",
                "TechSupport",
                "StreamingTV",
                "StreamingMovies",
                "Contract",
                "PaperlessBilling",
                "PaymentMethod",
                "MonthlyCharges",
                "TotalCharges"
            ]
        )

        # Use the existing trained model.

        probabilities = model.predict_proba(customer_df)[0]

        classes = list(model.classes_)

        churn_index = next(
            (
                index
                for index, class_value in enumerate(classes)
                if str(class_value) == "1"
            ),
            None
        )

        if churn_index is None:
            raise ValueError("Churn class 1 not found in model classes.")

        churn_probability = float(
            probabilities[churn_index]
        )

        # Use the original saved threshold.

        prediction = (
            1 if churn_probability >= threshold else 0
        )

        status = (
            "Likely to Churn"
            if prediction == 1
            else "Likely to Stay"
        )

        return {
            "status": status,
            "prediction": prediction,
            "churn_probability": round(churn_probability, 6),
            "stay_probability": round(
                1 - churn_probability, 6
            ),
            "threshold": threshold
        }

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        )
