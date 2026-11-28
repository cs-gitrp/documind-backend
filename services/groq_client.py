"""
groq_client.py — one shared Groq client for the whole backend.

The Groq SDK already retries 429 (rate limit), 408/409 and 5xx responses with
exponential backoff and honours the Retry-After header. The free tier hits 429
often, so we raise the retry count well above the SDK default of 2.

Tune with env vars:
  GROQ_MAX_RETRIES   (default 6)
  GROQ_TIMEOUT_S     (default 60)
"""

import os

from groq import Groq

from config import GROQ_API_KEY

GROQ_MAX_RETRIES = int(os.getenv("GROQ_MAX_RETRIES", "6"))
GROQ_TIMEOUT_S = float(os.getenv("GROQ_TIMEOUT_S", "60"))

client = Groq(
    api_key=GROQ_API_KEY,
    max_retries=GROQ_MAX_RETRIES,
    timeout=GROQ_TIMEOUT_S,
)
