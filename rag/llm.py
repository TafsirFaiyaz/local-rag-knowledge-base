"""LLM backends: native Ollama and OpenAI-compatible chat completions."""

from __future__ import annotations

from typing import Any, Protocol

import httpx

from config import Settings


class LLMError(RuntimeError):
    """A recoverable generation failure; callers may fall back to extraction."""


class LLMClient(Protocol):
    provider: str
    model: str

    def generate(self, system_prompt: str, user_prompt: str) -> str: ...

    def health(self) -> dict[str, Any]: ...


class OllamaClient:
    provider = "ollama"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        timeout_seconds: float = 180.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = httpx.Timeout(timeout_seconds, connect=10.0)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _chat(self, payload: dict[str, Any]) -> httpx.Response:
        with httpx.Client(timeout=self.timeout) as client:
            return client.post(f"{self.base_url}/api/chat", json=payload)

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
        }

        try:
            response = self._chat(payload)
            if response.status_code in {400, 422}:
                # Older Ollama builds and some models reject structured output.
                payload.pop("format", None)
                response = self._chat(payload)
        except httpx.HTTPError as exc:
            raise LLMError(
                f"Cannot reach Ollama at {self.base_url}. Start it with "
                f"`ollama serve` and pull the model with `ollama pull {self.model}`. "
                f"Details: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise LLMError(
                f"Ollama returned HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )

        try:
            data = response.json()
            content = data["message"]["content"]
        except (ValueError, KeyError, TypeError) as exc:
            raise LLMError("Ollama returned an unexpected response shape") from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMError("Ollama returned an empty completion")
        return content

    def health(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=httpx.Timeout(5.0)) as client:
                response = client.get(f"{self.base_url}/api/tags")
            response.raise_for_status()
            models = [
                str(item.get("name", ""))
                for item in response.json().get("models", [])
            ]
            model_available = self.model in models or any(
                model.split(":", 1)[0] == self.model.split(":", 1)[0]
                for model in models
            )
            return {
                "ok": True,
                "provider": self.provider,
                "model": self.model,
                "model_available": model_available,
                "models": models[:20],
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": self.provider,
                "model": self.model,
                "error": str(exc),
            }


class OpenAIClient:
    provider = "openai"

    def __init__(
        self,
        *,
        base_url: str,
        model: str,
        api_key: str = "",
        timeout_seconds: float = 180.0,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = httpx.Timeout(timeout_seconds, connect=10.0)
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def generate(self, system_prompt: str, user_prompt: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        endpoint = f"{self.base_url}/chat/completions"

        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.post(
                    endpoint, headers=self._headers(), json=payload
                )
                if response.status_code in {400, 404, 422}:
                    payload.pop("response_format", None)
                    response = client.post(
                        endpoint, headers=self._headers(), json=payload
                    )
        except httpx.HTTPError as exc:
            raise LLMError(
                f"Cannot reach the OpenAI-compatible endpoint at {endpoint}. "
                f"Details: {exc}"
            ) from exc

        if response.status_code >= 400:
            raise LLMError(
                f"LLM endpoint returned HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )

        try:
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError(
                "LLM endpoint returned an unexpected response shape"
            ) from exc

        if not isinstance(content, str) or not content.strip():
            raise LLMError("LLM endpoint returned an empty completion")
        return content

    def health(self) -> dict[str, Any]:
        try:
            with httpx.Client(timeout=httpx.Timeout(5.0)) as client:
                response = client.get(
                    f"{self.base_url}/models", headers=self._headers()
                )
            response.raise_for_status()
            return {
                "ok": True,
                "provider": self.provider,
                "model": self.model,
            }
        except Exception as exc:
            return {
                "ok": False,
                "provider": self.provider,
                "model": self.model,
                "error": str(exc),
            }


def build_llm(settings: Settings) -> LLMClient | None:
    if settings.llm_provider == "none":
        return None
    if settings.llm_provider == "ollama":
        return OllamaClient(
            base_url=settings.ollama_base_url,
            model=settings.ollama_model,
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    if settings.llm_provider == "openai":
        return OpenAIClient(
            base_url=settings.openai_base_url,
            model=settings.openai_model,
            api_key=settings.openai_api_key,
            timeout_seconds=settings.llm_timeout_seconds,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )
    raise ValueError(f"Unsupported LLM provider: {settings.llm_provider}")
