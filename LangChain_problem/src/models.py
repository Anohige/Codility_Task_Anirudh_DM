"""
Helper module for Smart Support Router
This file is READ-ONLY for candidates - do not modify.
"""

from pydantic import BaseModel, Field
from typing import Literal


class EmailClassification(BaseModel):
    """Structure for email classification output."""
    category: Literal["Technical Support", "Billing", "General Feedback"] = Field(
        description="The category of the customer email"
    )
    confidence: float = Field(
        description="Confidence score between 0 and 1"
    )
    routed_response: str = Field(
        description="The response from the specialized department"
    )
