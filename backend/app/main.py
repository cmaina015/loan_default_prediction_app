from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import traceback

from backend.app.schema import LoanApplication, PredictionResponse
from backend.app.model_loader import load_model

app = FastAPI(
    title="Loan Default Detection API",
    version="1.0.0",
    description="API for predicting loan default risk using a saved machine learning pipeline."
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {"message": "Loan Default Detection API is running."}


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictionResponse)
def predict(application: LoanApplication):
    try:
        model = load_model()

        input_df = pd.DataFrame([application.model_dump()])
        print("Incoming input:")
        print(input_df)

        prediction = int(model.predict(input_df)[0])

        probability_default = None
        probability_non_default = None

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(input_df)[0]
            probability_non_default = float(probabilities[0])
            probability_default = float(probabilities[1])

        label = "Default Risk" if prediction == 1 else "Low Default Risk"

        return PredictionResponse(
            prediction=prediction,
            label=label,
            probability_default=probability_default,
            probability_non_default=probability_non_default,
        )

    except Exception as e:
        print("Prediction error:")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))