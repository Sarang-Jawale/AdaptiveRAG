"""
Verification result model for faithfulness checking.
"""

from typing import List

from pydantic import BaseModel, Field


class VerificationResult(BaseModel):
    """Structured output from the verify_answer node."""

    faithful: bool = Field(
        description="True if every claim in the answer is directly supported by the evidence."
    )
    reason: str = Field(
        description="One-sentence explanation of the faithfulness verdict."
    )
    unsupported_claims: List[str] = Field(
        default_factory=list,
        description="List of specific claims in the answer that are not supported by the evidence.",
    )
