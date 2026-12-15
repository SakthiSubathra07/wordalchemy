"""Glue: templates + provider + formatter."""
from __future__ import annotations

from typing import Any, Dict, Iterator, Optional, Tuple

from core.formatter import FormattedOutput, format_output
from core.providers import LLMProvider
from core.templates import PromptTemplate, get_template

PRESETS: Dict[str, float] = {"Precise": 0.2, "Balanced": 0.7, "Creative": 1.0}
TASK_DEFAULT = "Task default"
CUSTOM = "Custom"
PRESET_CHOICES = (TASK_DEFAULT, *PRESETS, CUSTOM)


def resolve_temperature(preset: str, custom_value: float, task_default: float) -> float:
    """Pick the temperature for a preset choice."""
    if preset in PRESETS:
        return PRESETS[preset]
    if preset == CUSTOM:
        return custom_value
    return task_default


class WritingAssistant:
    """Runs a task template through an LLM provider."""

    def __init__(self, provider: LLMProvider) -> None:
        self.provider = provider

    def prepare(self, task_key: str, inputs: Dict[str, Any]) -> Tuple[PromptTemplate, str, str]:
        """Validate inputs and build prompts. Raises ``ValueError`` for missing fields."""
        template = get_template(task_key)
        system_prompt, user_prompt = template.build(inputs)
        return template, system_prompt, user_prompt

    def generate_raw(self, task_key: str, inputs: Dict[str, Any], temperature: float,
                     max_tokens: Optional[int] = None) -> str:
        """Generate the full raw (Markdown) output."""
        template, system_prompt, user_prompt = self.prepare(task_key, inputs)
        return self.provider.generate(system_prompt, user_prompt, temperature,
                                      max_tokens or template.max_tokens)

    def stream_raw(self, task_key: str, inputs: Dict[str, Any], temperature: float,
                   max_tokens: Optional[int] = None) -> Iterator[str]:
        """Stream the raw output chunk by chunk."""
        template, system_prompt, user_prompt = self.prepare(task_key, inputs)
        yield from self.provider.stream(system_prompt, user_prompt, temperature,
                                        max_tokens or template.max_tokens)

    @staticmethod
    def render(raw: str, task_key: str, fmt: str,
               inputs: Optional[Dict[str, Any]] = None) -> FormattedOutput:
        """Format raw output."""
        return format_output(raw, task_key, fmt, inputs)
