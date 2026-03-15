from pathlib import Path
import joblib
import sys
import types

from .feature_engineering import FeatureEngineeringTransformer

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = BASE_DIR / "artifacts" / "loan_default_deployment_pipeline.pkl"

model = None

# Make the custom transformer available under the name expected by the pickle
import __main__
setattr(__main__, "FeatureEngineeringTransformer", FeatureEngineeringTransformer)


def load_model():
    global model

    if model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        model = joblib.load(MODEL_PATH)

    return model