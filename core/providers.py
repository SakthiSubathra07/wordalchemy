"""LLM provider abstraction with Gemini, OpenAI and an offline demo provider."""
from __future__ import annotations

import logging
import os
from abc import ABC, abstractmethod
from typing import Iterator, Mapping, Optional

logger = logging.getLogger(__name__)

DEFAULT_MODELS = {"gemini": "gemini-2.5-flash", "openai": "gpt-4o-mini", "demo": "demo"}
REQUEST_TIMEOUT_SECONDS = 60


class ProviderError(Exception):
    """An error whose message is safe and friendly to show to the user."""


def clamp_temperature(value: float, max_temperature: float = 2.0) -> float:
    """Clamp ``value`` into ``[0.0, max_temperature]``; invalid input becomes 0.7."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return 0.7
    if number != number:  # NaN
        return 0.7
    return max(0.0, min(number, max_temperature))


def translate_error(exc: Exception, provider_label: str) -> ProviderError:
    """Convert an SDK exception into a friendly :class:`ProviderError`."""
    logger.debug("Provider call failed", exc_info=exc)
    text = f"{type(exc).__name__} {exc}".lower()
    if any(t in text for t in ("429", "rate limit", "ratelimit", "quota", "resource_exhausted")):
        return ProviderError(
            f"{provider_label} says you've hit a rate or quota limit. "
            "Wait a minute and try again, or switch provider."
        )
    if any(t in text for t in ("timeout", "timed out", "deadline")):
        return ProviderError(f"{provider_label} took too long to respond. Please try again.")
    if any(t in text for t in ("401", "403", "api key", "api_key", "unauthorized",
                               "permission", "authentication")):
        return ProviderError(
            f"{provider_label} rejected the API key. Check the key in your .env file."
        )
    if "404" in text or "not found" in text:
        return ProviderError(
            f"{provider_label} could not find that model. Check the model name in the sidebar or .env."
        )
    if any(t in text for t in ("connection", "network", "resolve")):
        return ProviderError(f"Could not reach {provider_label}. Check your internet connection.")
    return ProviderError(f"Something went wrong while contacting {provider_label}. Please try again.")


class LLMProvider(ABC):
    """Common interface: ``generate`` for full text, ``stream`` for chunks."""

    name = "base"
    label = "Base"
    env_key: Optional[str] = None
    model_env: Optional[str] = None
    max_temperature = 2.0

    def __init__(self, api_key: str, model: str) -> None:
        self._api_key = api_key
        self.model = model

    def clamp(self, temperature: float) -> float:
        """Clamp temperature to this provider's supported range."""
        return clamp_temperature(temperature, self.max_temperature)

    @abstractmethod
    def _generate(self, system_prompt: str, user_prompt: str, temperature: float,
                  max_tokens: int) -> str:
        """Return the full completion text."""

    @abstractmethod
    def _stream(self, system_prompt: str, user_prompt: str, temperature: float,
                max_tokens: int) -> Iterator[str]:
        """Yield completion text chunks."""

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.7,
                 max_tokens: int = 2048) -> str:
        """Generate a full response, converting SDK errors to ``ProviderError``."""
        temp = self.clamp(temperature)
        try:
            text = self._generate(system_prompt, user_prompt, temp, max_tokens)
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001 - translated for the user
            raise translate_error(exc, self.label) from None
        if not text or not text.strip():
            raise ProviderError(
                f"{self.label} returned an empty response. It may have been blocked by a safety filter; "
                "try rewording your input."
            )
        return text.strip()

    def stream(self, system_prompt: str, user_prompt: str, temperature: float = 0.7,
               max_tokens: int = 2048) -> Iterator[str]:
        """Stream a response chunk by chunk, converting SDK errors to ``ProviderError``."""
        temp = self.clamp(temperature)
        produced = False
        try:
            for chunk in self._stream(system_prompt, user_prompt, temp, max_tokens):
                if chunk:
                    produced = True
                    yield chunk
        except ProviderError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise translate_error(exc, self.label) from None
        if not produced:
            raise ProviderError(
                f"{self.label} returned an empty response. It may have been blocked by a safety filter; "
                "try rewording your input."
            )


class GeminiProvider(LLMProvider):
    """Google Gemini via the ``google-genai`` SDK."""

    name = "gemini"
    label = "Gemini"
    env_key = "GEMINI_API_KEY"
    model_env = "GEMINI_MODEL"
    max_temperature = 2.0

    def _client_and_config(self, system_prompt: str, temperature: float, max_tokens: int):
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=self._api_key,
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_SECONDS * 1000),
        )
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            max_output_tokens=max_tokens,
        )
        return client, config

    def _generate(self, system_prompt, user_prompt, temperature, max_tokens):
        client, config = self._client_and_config(system_prompt, temperature, max_tokens)
        response = client.models.generate_content(
            model=self.model, contents=user_prompt, config=config)
        return response.text or ""

    def _stream(self, system_prompt, user_prompt, temperature, max_tokens):
        client, config = self._client_and_config(system_prompt, temperature, max_tokens)
        for chunk in client.models.generate_content_stream(
                model=self.model, contents=user_prompt, config=config):
            if chunk.text:
                yield chunk.text


class OpenAIProvider(LLMProvider):
    """OpenAI via the ``openai`` SDK (Chat Completions)."""

    name = "openai"
    label = "OpenAI"
    env_key = "OPENAI_API_KEY"
    model_env = "OPENAI_MODEL"
    max_temperature = 2.0

    def _client(self):
        from openai import OpenAI

        return OpenAI(api_key=self._api_key, timeout=REQUEST_TIMEOUT_SECONDS)

    @staticmethod
    def _messages(system_prompt: str, user_prompt: str) -> list:
        return [{"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}]

    def _generate(self, system_prompt, user_prompt, temperature, max_tokens):
        response = self._client().chat.completions.create(
            model=self.model, messages=self._messages(system_prompt, user_prompt),
            temperature=temperature, max_completion_tokens=max_tokens)
        return response.choices[0].message.content or ""

    def _stream(self, system_prompt, user_prompt, temperature, max_tokens):
        stream = self._client().chat.completions.create(
            model=self.model, messages=self._messages(system_prompt, user_prompt),
            temperature=temperature, max_completion_tokens=max_tokens, stream=True)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content


_DEMO_TEXT = {
    "social": (
        "### Variation 1\nTurning rough ideas into polished words is a craft. Start small, edit boldly. "
        "✨ #Writing #Creativity\n\n"
        "### Variation 2\nHot take: your first draft is just raw material. Refine it. "
        "#WritingTips #Content\n\n"
        "### Variation 3\nGreat writing is rewriting. What are you polishing today? #AmWriting"
    ),
    "email": (
        "Subject: Quick follow-up on our conversation\n\nHi there,\n\n"
        "Thanks for your time earlier. I wanted to follow up on the key points we covered "
        "and suggest a next step.\n\nBest regards,\nYour Name"
    ),
    "code": (
        "## Overview\nThis is a demo explanation of the code you provided.\n\n"
        "## Walkthrough\n1. The code defines its inputs.\n2. It processes them.\n3. It returns a result.\n\n"
        "## Complexity and pitfalls\nTime complexity is O(n). Watch out for empty input.\n"
    ),
    "blog": (
        "# A Demo Blog Post\n\nThis offline demo shows how WordAlchemy lays out a post.\n\n"
        "## First Idea\nExplain the first idea here.\n\n## Second Idea\nExplain the second idea here.\n\n"
        "## Conclusion\nWrap up with a clear takeaway."
    ),
}


class DemoProvider(LLMProvider):
    """Offline provider returning canned text, for trying the UI without an API key."""

    name = "demo"
    label = "Demo (offline)"
    max_temperature = 2.0

    def _text(self, system_prompt: str) -> str:
        lowered = system_prompt.lower()
        for key, marker in (("social", "social media"), ("email", "email"), ("code", "code")):
            if marker in lowered:
                return _DEMO_TEXT[key]
        return _DEMO_TEXT["blog"]

    def _generate(self, system_prompt, user_prompt, temperature, max_tokens):
        return self._text(system_prompt)

    def _stream(self, system_prompt, user_prompt, temperature, max_tokens):
        import time

        for word in self._text(system_prompt).split(" "):
            time.sleep(0.01)
            yield word + " "


PROVIDERS = {"gemini": GeminiProvider, "openai": OpenAIProvider, "demo": DemoProvider}


def default_model(name: str, env: Optional[Mapping[str, str]] = None) -> str:
    """Model name from the environment (``GEMINI_MODEL``/``OPENAI_MODEL``), else a fallback."""
    env = os.environ if env is None else env
    cls = PROVIDERS[name]
    return (cls.model_env and env.get(cls.model_env)) or DEFAULT_MODELS[name]


def get_provider(name: str, model: Optional[str] = None,
                 env: Optional[Mapping[str, str]] = None) -> LLMProvider:
    """Build a provider by name, reading its API key from the environment."""
    env = os.environ if env is None else env
    key_name = (name or "").lower()
    if key_name not in PROVIDERS:
        raise ProviderError(f"Unknown provider '{name}'. Choose one of: {', '.join(PROVIDERS)}.")
    cls = PROVIDERS[key_name]
    api_key = ""
    if cls.env_key:
        api_key = (env.get(cls.env_key) or "").strip()
        if not api_key:
            raise ProviderError(
                f"No {cls.env_key} found. Add it to your .env file (see .env.example) and restart the app, "
                "or pick the Demo provider to try the interface."
            )
    return cls(api_key=api_key, model=(model or default_model(key_name, env)).strip())
