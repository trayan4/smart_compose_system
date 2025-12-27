import os
import math
import numpy as np
from dotenv import load_dotenv
from openai import OpenAI
from models.base import BaseSmartComposeModel

# ------------------------------------------------------------------
# Setup
# ------------------------------------------------------------------

load_dotenv()
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
MODEL = os.environ.get("GPT4OMINI_FINETUNED_MODEL")

SYSTEM_PROMPT = """
You are a Smart Compose engine.
Generate only the minimal continuation of the user's text.
You may generate partial words.
Prefer business email tone.
Do not complete full sentences unless very confident.
"""

FEW_SHOT = [
    ("how are you doi", "ng"),
    ("I am writing to thank you for", " your time"),
    ("Please let me know if you have any", " questions"),
]

# ------------------------------------------------------------------
# Entropy utilities
# ------------------------------------------------------------------

def token_entropy(top_logprobs):
    """
    Compute entropy (nats) from top-k logprobs for a single token.
    """
    probs = [math.exp(t.logprob) for t in top_logprobs if t.logprob is not None]
    Z = sum(probs)
    if Z == 0:
        return float("inf")

    probs = [p / Z for p in probs]
    return -sum(p * math.log(p) for p in probs)


def sequence_entropy(choice):
    """
    Mean entropy across generated tokens.
    """
    entropies = []

    for token_info in choice.logprobs.content:
        if not token_info.top_logprobs:
            continue

        if len(token_info.top_logprobs) > 1:
            entropies.append(token_entropy(token_info.top_logprobs))

    return sum(entropies) / len(entropies) if entropies else float("inf")


# ------------------------------------------------------------------
# Smart Compose Model
# ------------------------------------------------------------------

class GPT4oMiniFineTunedSmartComposeModel(BaseSmartComposeModel):

    supports_token_count = False

    def __init__(self):
        self.model = MODEL

    def generate(self, context, max_new_tokens=3):
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]

        for inp, out in FEW_SHOT:
            messages.append({"role": "user", "content": inp})
            messages.append({"role": "assistant", "content": out})

        messages.append({"role": "user", "content": context})
        # print("Sending messages to fine-tuned gpt4omini model:")

        try:
            response = client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_new_tokens,
                temperature=0.2,
                logprobs=True,
                top_logprobs=5,
            )

            choice = response.choices[0]
            text = choice.message.content or ""

            if not text:
                return None, None, None
            
            # ----------------------------------------------------------
            # Confidence (mean token probability)
            # ----------------------------------------------------------

            token_logprobs = [
                t.logprob
                for t in choice.logprobs.content
                if t.logprob is not None
            ]

            if not token_logprobs:
                confidence = 0.0
            else:
                confidence = float(math.exp(sum(token_logprobs) / len(token_logprobs)))

            # ----------------------------------------------------------
            # Entropy (decisiveness)
            # ----------------------------------------------------------

            entropy = sequence_entropy(choice)

            # ----------------------------------------------------------
            # Guardrails (Smart Compose specific)
            # ----------------------------------------------------------

            # # Too uncertain or ambiguous
            if confidence < 0.55 or entropy > 0.9:
                print("Suppressing suggestion due to low confidence or high entropy.")
                return None, None, None

            return text, confidence, entropy

        except Exception as e:
            print("GPT4o-mini fine-tuned error:", e)
            return None, None, None
