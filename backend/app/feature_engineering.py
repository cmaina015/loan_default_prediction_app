import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class FeatureEngineeringTransformer(BaseEstimator, TransformerMixin):
    def __init__(self):
        pass

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if "person_income" in X.columns:
            X["person_income_log"] = np.log1p(X["person_income"])

        if {"loan_amnt", "person_income"}.issubset(X.columns):
            X["debt_to_income"] = X["loan_amnt"] / (X["person_income"] + 1)

        if {"credit_score", "person_income"}.issubset(X.columns):
            X["credit_income_ratio"] = X["credit_score"] / (X["person_income"] + 1)

        if {"person_emp_exp", "person_income"}.issubset(X.columns):
            X["experience_income"] = X["person_emp_exp"] * X["person_income"]

        if "person_age" in X.columns:
            X["age_group"] = pd.cut(
                X["person_age"],
                bins=[18, 25, 35, 50, 100],
                labels=["Young", "Adult", "MidAge", "Senior"],
                include_lowest=True
            )

        if {"loan_amnt", "loan_int_rate"}.issubset(X.columns):
            X["interest_burden"] = X["loan_amnt"] * X["loan_int_rate"]

        if {"person_income", "person_emp_exp"}.issubset(X.columns):
            X["income_per_experience"] = X["person_income"] / (X["person_emp_exp"] + 1)

        return X