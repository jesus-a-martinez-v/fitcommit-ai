from typing import List

from pydantic import BaseModel, Field


class ImageAnalysisRequest(BaseModel):
    """
    Request model for analyzing body scan images.
    """
    images: List[str] = Field(
        ...,
        description="List of image URLs representing different body views (front, side, back)."
    )
    age: int = Field(
        ..., ge=0, le=120,
        description="Age of the person in years."
    )
    heightCms: float = Field(
        ..., gt=0,
        description="Height of the person in centimeters."
    )
    weightKgs: float = Field(
        ..., gt=0,
        description="Weight of the person in kilograms."
    )


class ImageAnalysisOutput(BaseModel):
    """
    Output model for body composition analysis.
    """
    bodyFat: str = Field(
        ...,
        description="Estimated body fat percentage expressed as a string with '%' (e.g., '19%')."
    )
    rationale: str = Field(
        ...,
        description="Detailed explanation of how the estimate was derived based on visual indicators."
    )
