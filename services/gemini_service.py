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
from services.diagnostics_service import diagnostics_service


def _classify_ai_error(err_msg: str) -> str:
    low = (err_msg or "").lower()
    if any(k in low for k in ("401", "403", "api_key_invalid", "permission_denied", "unauthenticated", "invalid api key")):
        return "ai_auth_error"
    if any(k in low for k in ("429", "resource_exhausted", "quota")):
        return "ai_quota_exceeded_429"
    if any(k in low for k in ("deadline", "timeout", "504", "timed out")):
        return "ai_timeout"
    if any(k in low for k in ("404", "not_found", "no longer available")):
        return "ai_model_not_found"
    if any(k in low for k in ("503", "unavailable", "overloaded")):
        return "ai_provider_unavailable"
    return "ai_error"


class GeminiService:
    """Manages LLM generation using the official Google Gen AI Python SDK."""

    FALLBACK_CHAIN = [
        "gemini-3.1-flash-lite",
        "gemini-3.1-flash-lite-preview",
        "gemini-flash-latest",
    ]

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self.api_key = (api_key if api_key is not None else settings.GEMINI_API_KEY).strip()
        self.model = (model or settings.GEMINI_MODEL or "gemini-3.1-flash-lite").strip()
        self._client: Optional[genai.Client] = None
        self._init_client()

    def _init_client(self) -> None:
        """Initialize the Google Gen AI client if a valid non-placeholder API key is present."""
        key = self.api_key
        if key and key.lower() not in ("your_gemini_api_key_here", "todo", "your_api_key", "none") and len(key) > 15:
            try:
                self._client = genai.Client(
                    api_key=key,
                    http_options=types.HttpOptions(timeout=5000),
                )
            except Exception as e:
                print(f"[GeminiService] Warning: Failed to initialize genai.Client ({type(e).__name__})")
                self._client = None
        else:
            self._client = None

    def refresh_from_settings(self) -> None:
        """Refresh API key/model dynamically if environment changed after startup."""
        latest_key = settings.GEMINI_API_KEY
        latest_model = settings.GEMINI_MODEL
        if latest_key != self.api_key or latest_model != self.model:
            self.api_key = latest_key
            self.model = latest_model
            self._init_client()

    def is_available(self) -> bool:
        """Check honestly if Gemini client is configured and initialized (never performs paid calls)."""
        return self._client is not None and bool(self.api_key) and len(self.api_key) > 15

    def verify_live_connectivity(self) -> Dict[str, Any]:
        """Execute a minimal genuine inference test cleanly for setup/CI verification."""
        res = self.generate_response(prompt="Reply with OK.", temperature=0.0)
        return {
            "configured": self.is_available(),
            "inference_ok": bool(res.get("success")),
            "model_used": res.get("model"),
            "error_category": res.get("error_category", "none"),
        }

    def generate_response(
        self,
        prompt: str,
        system_instruction: Optional[str] = None,
        temperature: float = 0.2,
    ) -> Dict[str, Any]:
        """
        Generate text content using the configured Gemini model within a strict bounded latency budget.
        Returns 'success', 'content', 'model', 'error', and 'error_category'.
        """
        if not self.is_available():
            diagnostics_service.record_ai_inference("unavailable", self.model, "ai_not_configured")
            return {
                "success": False,
                "content": "",
                "model": self.model,
                "error": "API_KEY_MISSING",
                "error_category": "ai_not_configured",
            }

        deadline = time.monotonic() + 6.5
        config = types.GenerateContentConfig(
            temperature=temperature,
            system_instruction=system_instruction if system_instruction else None,
        )

        # Build deduplicated ordered candidate models starting with configured model
        candidates: List[str] = []
        for m in [self.model] + self.FALLBACK_CHAIN:
            if m and m not in candidates:
                candidates.append(m)

        last_err = ""
        last_cat = "ai_error"
        for idx, cand_model in enumerate(candidates):
            if idx > 0 and time.monotonic() >= (deadline - 1.0):
                break
            try:
                response = self._client.models.generate_content(
                    model=cand_model,
                    contents=prompt,
                    config=config,
                )
                text = (response.text or "").strip() if response else ""
                if text:
                    diagnostics_service.record_ai_inference("ok", cand_model, "none")
                    return {
                        "success": True,
                        "content": text,
                        "model": cand_model,
                        "error": None,
                        "error_category": "none",
                    }
                last_err = "Empty text response from Gemini model."
                last_cat = "ai_empty_response"
            except Exception as e:
                last_err = str(e)
                last_cat = _classify_ai_error(last_err)
                # Abort fallback chain immediately on auth errors or deadline timeouts
                if last_cat in ("ai_auth_error", "ai_timeout"):
                    break

        diagnostics_service.record_ai_inference(last_cat, self.model, last_cat)
        return {
            "success": False,
            "content": "",
            "model": self.model,
            "error": last_err,
            "error_category": last_cat,
        }


# Global singleton instance
gemini_service = GeminiService()

