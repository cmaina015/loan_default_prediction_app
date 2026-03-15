from typing import Optional
from pydantic import BaseModel, Field


class LoanApplication(BaseModel):
    person_age: float = Field(..., ge=18, description="Applicant age")
    person_gender: str = Field(..., description="Applicant gender")
    person_education: str = Field(..., description="Highest education level")
    person_income: float = Field(..., gt=0, description="Annual income")
    person_emp_exp: float = Field(..., ge=0, description="Employment experience in years")
    person_home_ownership: str = Field(..., description="Home ownership status")
    loan_amnt: float = Field(..., gt=0, description="Loan amount requested")
    loan_intent: str = Field(..., description="Purpose of the loan")
    loan_int_rate: float = Field(..., ge=0, description="Loan interest rate")
    loan_percent_income: float = Field(..., ge=0, description="Loan amount as percent of income")
    cb_person_cred_hist_length: float = Field(..., ge=0, description="Credit history length")
    credit_score: int = Field(..., ge=0, description="Applicant credit score")
    previous_loan_defaults_on_file: str = Field(..., description="Whether applicant has previous defaults")


class PredictionResponse(BaseModel):
    prediction: int
    label: str
    probability_default: Optional[float] = None
    probability_non_default: Optional[float] = None