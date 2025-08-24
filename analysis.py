import json
import os
from typing import List

import requests
from dotenv import load_dotenv, find_dotenv

from models.models import ImageAnalysisRequest, ImageAnalysisOutput

load_dotenv(find_dotenv())


class BodyFatEstimator:
    """
    A class to estimate body fat percentage using AI analysis of body scan images.
    """

    def __init__(self, api_key: str = None):
        """
        Initialize the BodyFatEstimator with an API key.
        
        Args:
            api_key: OpenRouter API key. If not provided, will try to get from environment variable.
        """
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY")
        if not self.api_key:
            raise ValueError(
                "OpenRouter API key is required. Set OPENROUTER_API_KEY environment variable or pass it to constructor.")

        self.base_url = "https://openrouter.ai/api/v1/chat/completions"
        self.analysis_model = "openai/gpt-4.1"  # For individual image analysis
        self.consolidation_model = "openai/gpt-4.1"  # For consolidating results

    def estimate(self, request: ImageAnalysisRequest) -> ImageAnalysisOutput:
        """
        Estimate body fat percentage based on body scan images and personal metrics.
        
        Args:
            request: ImageAnalysisRequest containing images and personal metrics
            
        Returns:
            ImageAnalysisOutput with estimated body fat percentage and rationale
        """
        # Step 1: Analyze each image individually
        individual_analyses = []
        for image_url in request.images:
            analysis = self._analyze_single_image(image_url, request)
            individual_analyses.append(analysis)

        # Step 2: Consolidate all analyses using GPT-4.1
        final_result = self._consolidate_analyses(individual_analyses)

        return final_result

    def _analyze_single_image(self, image_url: str, request: ImageAnalysisRequest) -> str:
        """
        Analyze a single image using GPT-4o.
        
        Args:
            image_url: URL of the image to analyze
            request: The original request containing personal metrics
            
        Returns:
            Analysis text from the AI model
        """
        # Prepare the prompt with personal metrics
        prompt = (
            f"Here is a photo of me. Can you estimate my body fat percentage please? "
            f"I am {request.age} years old, {request.heightCms} cms and {request.weightKgs} kgs. Thanks!"
        )

        # Prepare the messages for the API call
        messages = [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": prompt
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": str(image_url)
                        }
                    }
                ]
            }
        ]

        # Prepare the payload
        payload = {
            "model": self.analysis_model,
            "messages": messages
        }

        # Make the API call
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        try:
            # import json
            # print(json.dumps(payload, indent=4))
            # print(json.dumps(headers, indent=4))
            response = requests.post(self.base_url, headers=headers, json=payload)
            response.raise_for_status()

            # Parse the response
            result = response.json()
            ai_response = result["choices"][0]["message"]["content"]

            return ai_response

        except requests.exceptions.RequestException as e:
            raise Exception(f"API request failed for image {image_url}: {str(e)}")
        except (KeyError, IndexError) as e:
            raise Exception(f"Failed to parse API response for image {image_url}: {str(e)}")

    def _consolidate_analyses(self, individual_analyses: List[str]) -> ImageAnalysisOutput:
        """
        Consolidate multiple image analyses into a single result using GPT-4.1.
        
        Args:
            individual_analyses: List of analysis texts from individual images
            
        Returns:
            Consolidated ImageAnalysisOutput
        """
        # Prepare the system prompt
        system_prompt = (
            "You are given an array of previous responses, each containing an analysis of a different image.\n\n"
            "Your task is to produce a JSON with the following fields:\n\n"
            "* `bodyFat`: A single body fat percentage (e.g., \"12%\") that best represents the overall estimate based on all analyses. Do **not** use ranges (e.g., \"10/12%\"). If it cannot be determined, set this field to `null`.\n"
            "* `rationale`: A concise, objective explanation justifying the chosen percentage, based on consolidated evidence from the analyses.\n\n"
            "**Instructions:**\n\n"
            "* ONLY return the JSON — no explanations, comments, or extra text.\n"
            "* If computation is required, use the **Calculator** tool."
        )

        # Prepare the user prompt with all analyses
        user_prompt = ""
        for i, analysis in enumerate(individual_analyses, 1):
            user_prompt += f"Image {i}:\n{analysis}\n\n"

        # Prepare the messages for the consolidation API call
        messages = [
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ]

        # Prepare the payload
        payload = {
            "model": self.consolidation_model,
            "messages": messages,
            "response_format": {"type": "json_object"}  # Ensure JSON response
        }

        # Make the API call
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }

        try:
            response = requests.post(self.base_url, headers=headers, json=payload)
            response.raise_for_status()

            # Parse the response
            result = response.json()
            ai_response = result["choices"][0]["message"]["content"]

            # Parse the JSON response
            try:
                parsed_response = json.loads(ai_response)
                body_fat = parsed_response.get("bodyFat", "15%")  # Default fallback
                rationale = parsed_response.get("rationale", "Analysis completed")

                # Handle null case
                if body_fat is None:
                    body_fat = "15%"  # Default fallback

                return ImageAnalysisOutput(
                    bodyFat=body_fat,
                    rationale=rationale
                )

            except json.JSONDecodeError:
                # Fallback if JSON parsing fails
                return ImageAnalysisOutput(
                    bodyFat="15%",
                    rationale=f"Consolidated analysis: {ai_response[:200]}..."
                )

        except requests.exceptions.RequestException as e:
            raise Exception(f"Consolidation API request failed: {str(e)}")
        except (KeyError, IndexError) as e:
            raise Exception(f"Failed to parse consolidation API response: {str(e)}")
