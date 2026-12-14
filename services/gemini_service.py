"""
Gemini Service for FoodieHelp AI
Interfaces with the official Google Gen AI SDK (google-genai) to generate grounded LLM responses.
Handles offline states, missing API keys, and error recovery gracefully.
"""

from __future__ import annotations

import os
import time
from typing import Optional, Dict, Any, List
from google import genai
from google.genai import types
from google.genai.errors import APIError

from config.settings import settings


class GeminiService:
    """Manages LLM generation using the official Google Gen AI Python SDK."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = api_key or settings.GEMINI_API_KEY
        self.model = model or settings.GEMINI_MODEL
        self._client: Optional[genai.Client] = None
        self._init_client()

    def _init_client(self) -> None:
        """Initialize the Google Gen AI client if API key is present."""
        if self.api_key and settings.is_gemini_configured():
            try:
                self._client = genai.Client(
                    api_key=self.api_key,
                    http_options=types.HttpOptions(timeout=8000),
                )
            except Exception as e:
                print(f"[GeminiService] Warning: Failed to initialize genai.Client ({type(e).__name__})")
                self._client = None
        else:
            self._client = None

    def is_available(self) -> bool:
        """Check if Gemini client is ready and configured."""
        return self._client is not None and settings.is_gemini_configured()

    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Generate text content using the configured Gemini model within a bounded latency budget.
        Returns a dictionary with 'content', 'success', 'model', and 'error' (if any).
        """
        if not self.is_available():
            return {
                "success": False,
                "content": (
                    "⚠️ **Gemini API Key Required**\n\n"
                    "Google Gemini API key is not yet configured or is using placeholder credentials.\n\n"
                    "**How to configure:**\n"
                    "1. Get a free API key at [Google AI Studio](https://aistudio.google.com/app/apikey).\n"
                    "2. Open the `.env` file in the project directory and set `GEMINI_API_KEY=your_actual_key`.\n"
                    "3. Alternatively, enter your key in the web app settings modal."
                ),
                "model": self.model,
                "error": "API_KEY_MISSING"
            }

        deadline = time.monotonic() + 11.0
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction if system_instruction else None,
        )

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=config,
            )

            text = (response.text or "").strip() if response else ""
            if text:
                return {
                    "success": True,
                    "content": text,
                    "model": self.model,
                    "error": None
                }
            raise ValueError("Empty text response from Gemini model.")

        except Exception as e:
            err_msg = str(e)
            is_deadline = any(k in err_msg.lower() for k in ("deadline", "timeout", "504", "timed out"))
            # Avoid cascading 20s+ stalls that trigger reverse-proxy 502s; only quick-retry if budget allows and not already timed out
            fallback_models = ["gemini-3.5-flash-lite"]
            for fb_model in fallback_models:
                if (time.monotonic() + 4.0) >= deadline or is_deadline:
                    break
                if self._client and fb_model != self.model:
                    try:
                        response = self._client.models.generate_content(
                            model=fb_model,
                            contents=prompt,
                            config=config,
                        )
                        text = (response.text or "").strip() if response else ""
                        if text:
                            return {
                                "success": True,
                                "content": text,
                                "model": fb_model,
                                "error": None
                            }
                    except Exception:
                        continue

            return {
                "success": False,
                "content": f"⚠️ **Gemini API Error**: {err_msg}",
                "model": self.model,
                "error": err_msg
            }


# Global singleton instance
gemini_service = GeminiService()

