"""
DeepSeek API Client - Sync wrapper with retry logic, rate limiting, and caching.

Handles:
- Chat completions with configurable temperature/model
- Automatic retry on 429/5xx with exponential backoff
- Response caching via Streamlit st.cache_data
- Token usage tracking
"""

import time
from typing import Optional, Dict, Any, List
from dataclasses import dataclass
import streamlit as st
import httpx
from tenacity import (
    retry,
    stop_after_attempt,
    wait_exponential,
    retry_if_exception_type,
)
from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Data Models
# ---------------------------------------------------------------------------

class ChatMessage(BaseModel):
    role: str = Field(..., description="system | user | assistant")
    content: str = Field(..., description="Message content")


class DeepSeekResponse(BaseModel):
    content: str
    model: str
    usage: Dict[str, int]  # {"prompt_tokens": X, "completion_tokens": Y, "total_tokens": Z}
    finish_reason: str


class DeepSeekError(Exception):
    """Custom exception for DeepSeek API errors."""
    def __init__(self, message: str, status_code: Optional[int] = None):
        self.status_code = status_code
        super().__init__(message)


# ---------------------------------------------------------------------------
# Retry Configuration
# ---------------------------------------------------------------------------

def _is_retryable_error(exception: Exception) -> bool:
    """Determine if an error should trigger a retry."""
    if isinstance(exception, httpx.HTTPStatusError):
        return exception.response.status_code in {429, 500, 502, 503, 504}
    if isinstance(exception, (httpx.TimeoutException, httpx.NetworkError)):
        return True
    return False


# ---------------------------------------------------------------------------
# Core Client
# ---------------------------------------------------------------------------

class DeepSeekClient:
    """
    Synchronous DeepSeek API client with built-in retry, caching, and error handling.

    Usage:
        client = DeepSeekClient(api_key="sk-...")
        response = client.chat([
            {"role": "system", "content": "Sen bir veri bilimcisin."},
            {"role": "user", "content": "Bu veri setini analiz et."}
        ])
    """

    BASE_URL = "https://api.deepseek.com/v1"
    DEFAULT_MODEL = "deepseek-chat"
    MAX_TOKENS_DEFAULT = 2048
    TEMPERATURE_DEFAULT = 0.3  # Low temp for analytical tasks

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_retries: int = 3,
        timeout: float = 60.0,
    ):
        """
        Initialize DeepSeek client.

        Args:
            api_key: DeepSeek API key. Falls back to st.secrets["DEEPSEEK_API_KEY"].
            base_url: Override API base URL.
            max_retries: Maximum retry attempts for retryable errors.
            timeout: HTTP request timeout in seconds.
        """
        self.api_key = api_key or st.secrets.get("DEEPSEEK_API_KEY")
        if not self.api_key:
            raise DeepSeekError(
                "API key bulunamadı. .streamlit/secrets.toml dosyasına "
                "DEEPSEEK_API_KEY ekleyin veya parametre olarak geçirin."
            )

        self.base_url = base_url or st.secrets.get("DEEPSEEK_BASE_URL", self.BASE_URL)
        self.max_retries = max_retries
        self.timeout = timeout
        self._client = httpx.Client(timeout=httpx.Timeout(timeout))

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def chat(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        use_cache: bool = True,
    ) -> DeepSeekResponse:
        """
        Send a chat completion request to DeepSeek.

        Args:
            messages: List of message dicts with 'role' and 'content' keys.
            model: Model name override (default: deepseek-chat).
            temperature: Sampling temperature (0-2). Lower = more deterministic.
            max_tokens: Maximum tokens in response.
            use_cache: Enable Streamlit caching for identical requests.

        Returns:
            DeepSeekResponse with content, model info, and token usage.
        """
        if use_cache:
            return self._cached_chat(
                tuple((m["role"], m["content"]) for m in messages),
                model or self.DEFAULT_MODEL,
                temperature or self.TEMPERATURE_DEFAULT,
                max_tokens or self.MAX_TOKENS_DEFAULT,
            )

        return self._send_request(messages, model, temperature, max_tokens)

    # -----------------------------------------------------------------------
    # Cached Wrapper
    # -----------------------------------------------------------------------

    @st.cache_data(ttl=3600, show_spinner=False)
    def _cached_chat(
        self,
        messages_tuple: tuple,
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> DeepSeekResponse:
        """Cached wrapper for chat requests. tuple is hashable for st.cache_data."""
        messages = [{"role": r, "content": c} for r, c in messages_tuple]
        return self._send_request(messages, model, temperature, max_tokens)

    # -----------------------------------------------------------------------
    # Request Handler
    # -----------------------------------------------------------------------

    def _send_request(
        self,
        messages: List[Dict[str, str]],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> DeepSeekResponse:
        """Send request with tenacity retry logic."""
        return self._make_request_with_retry(
            messages,
            model=model or self.DEFAULT_MODEL,
            temperature=temperature or self.TEMPERATURE_DEFAULT,
            max_tokens=max_tokens or self.MAX_TOKENS_DEFAULT,
        )

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=30),
        retry=retry_if_exception_type(httpx.HTTPStatusError),
        after=lambda retry_state: None,  # Logging hook can go here
    )
    def _make_request_with_retry(
        self,
        messages: List[Dict[str, str]],
        model: str,
        temperature: float,
        max_tokens: int,
    ) -> DeepSeekResponse:
        """Core HTTP request with retry wrapper."""
        url = f"{self.base_url}/chat/completions"

        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }

        try:
            response = self._client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            data = response.json()

            return DeepSeekResponse(
                content=data["choices"][0]["message"]["content"],
                model=data.get("model", model),
                usage=data.get("usage", {}),
                finish_reason=data["choices"][0].get("finish_reason", "unknown"),
            )

        except httpx.HTTPStatusError as e:
            status = e.response.status_code
            if status == 401:
                raise DeepSeekError("Geçersiz API key. Lütfen kontrol edin.", status)
            if status == 402:
                raise DeepSeekError("Bakiye yetersiz. Lütfen hesabınıza yükleme yapın.", status)
            if status == 429:
                raise  # Let tenacity retry
            raise DeepSeekError(f"HTTP {status}: {e.response.text}", status)

        except httpx.TimeoutException:
            raise DeepSeekError(
                f"DeepSeek API zaman aşımı ({self.timeout}s). "
                "Daha kısa bir metinle tekrar deneyin veya timeout değerini artırın."
            )

    # -----------------------------------------------------------------------
    # Convenience Methods
    # -----------------------------------------------------------------------

    def analyze_dataframe(
        self,
        df_summary: str,
        analysis_type: str = "eda",
        language: str = "tr",
    ) -> DeepSeekResponse:
        """
        Send a pre-formatted DataFrame summary for analysis.

        Args:
            df_summary: Text summary of the DataFrame (dtypes, shape, describe()).
            analysis_type: "eda", "cleaning", "model", "interpretation".
            language: Response language ("tr" or "en").
        """
        from .prompts import get_system_prompt, build_analysis_prompt

        system_prompt = get_system_prompt(analysis_type, language)
        user_prompt = build_analysis_prompt(df_summary, analysis_type)

        return self.chat([
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ])

    def clear_cache(self):
        """Clear Streamlit cache for fresh API calls."""
        self._cached_chat.clear()

    def __del__(self):
        """Cleanup HTTP client."""
        if hasattr(self, "_client"):
            self._client.close()
