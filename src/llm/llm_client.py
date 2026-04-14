import os
from groq import Groq


class LLMClient:
    def __init__(self):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not set")

        self.client = Groq(api_key=api_key)
        self.model = os.getenv(
            "GROQ_MODEL",
            "llama-3.3-70b-versatile"
        )

    def complete(self, prompt: str) -> str:
        print("🔥 CALLING REAL GROQ API")
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are an expert Vedic astrology AI assistant. "
                        "Use only provided chart and scripture evidence. "
                        "Focus on measurable life outcomes and avoid generic fluff."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt
                },
            ],
            temperature=0.35,
        )

        return response.choices[0].message.content