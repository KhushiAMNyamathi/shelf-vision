import json
import re
from vllm import SamplingParams


PROMPT = """You are a retail shelf analysis AI.
Carefully examine this image of a retail shelf or promotional flyer.
Extract ALL visible pricing and promotion information.

Return ONLY a valid JSON object — no markdown, no explanation:
{
  "products": [
    {
      "name": "product name",
      "brand": "brand or null",
      "mrp": "original price or null",
      "sale_price": "sale price or null",
      "discount": "e.g. 20% off or null",
      "promotion": "e.g. Buy 2 Get 1 Free or null",
      "currency": "INR or USD or as shown",
      "confidence": "high or medium or low"
    }
  ],
  "store_offers": "any banner or store-wide deal or null",
  "image_quality": "good or poor",
  "notes": "anything unclear"
}"""


def clean_output(raw: str) -> dict:
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass
    match = re.search(r'\{[\s\S]*\}', raw)
    if match:
        try:
            return json.loads(match.group())
        except json.JSONDecodeError:
            pass
    return {
        "error": "Could not parse output",
        "raw": raw[:300],
        "products": []
    }


class ShelfExtractor:
    def __init__(self, llm):
        self.llm = llm
        self.sampling = SamplingParams(
            temperature=0.1,
            max_tokens=1024,
        )

    def extract(self, img_b64: str) -> dict:
        messages = [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}
                },
                {"type": "text", "text": PROMPT}
            ]
        }]
        outputs = self.llm.chat(messages, sampling_params=self.sampling)
        raw = outputs[0].outputs[0].text
        result = clean_output(raw)
        return result