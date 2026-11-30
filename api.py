
import os
import json

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

app = FastAPI()


class Review(BaseModel):
    text: str


class Analysis(BaseModel):
    label: str
    score: int
    theme: str


@app.post("/analyze", response_model=Analysis)
def analyze(review: Review):

    prompt = (
        "Analyze this customer review.\n"
        "Return valid JSON with these fields:\n"
        "- label: positive, negative, or neutral\n"
        "- score: integer from 1 to 5\n"
        "- theme: one lowercase word for the main topic\n"
        f"Review: {review.text}\n"
        'Example: {"label": "positive", "score": 5, "theme": "taste"}'
    )

    try:
        response = client.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[
                {
                    "role": "system",
                    "content": "You are a customer feedback analysis assistant. Return only valid JSON."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            temperature=0.2,
            response_format={"type": "json_object"}
        )

        result = json.loads(response.choices[0].message.content)

        return Analysis(**result)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
