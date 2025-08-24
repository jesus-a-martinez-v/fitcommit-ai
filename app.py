from fastapi import FastAPI, HTTPException

from analysis import BodyFatEstimator
from models.models import ImageAnalysisOutput, ImageAnalysisRequest

app = FastAPI()

# Initialize the body fat estimator
estimator = BodyFatEstimator()


@app.post("/analyze_img_urls", response_model=ImageAnalysisOutput)
def analyze_img_urls(payload: ImageAnalysisRequest):
    """
    Analyze a set of body scan images along with basic personal metrics.
    """
    try:
        # Use the BodyFatEstimator to get the analysis
        result = estimator.estimate(payload)
        return result
    except Exception as e:
        # In a production app, you'd want proper error handling
        raise HTTPException(status_code=500, detail=str(e))
