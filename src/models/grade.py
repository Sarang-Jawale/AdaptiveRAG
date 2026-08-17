"""
Grading model for retrieved evidence sufficiency.

V1 had Grade(binary_score: str) which graded agent prose, not evidence.
V2 GradeResult grades whether retrieved chunks collectively answer the question.
"""

from pydantic import BaseModel, Field


class GradeResult(BaseModel):
    """Structured output for the grade_context node."""

    sufficient: bool = Field(
        description=(
            "True if the retrieved chunks collectively contain enough information "
            "to answer the user's question accurately. False if the chunks are "
            "irrelevant, incomplete, or missing key facts."
        )
    )
    reason: str = Field(
        description="One sentence explaining the grading decision."
    )
