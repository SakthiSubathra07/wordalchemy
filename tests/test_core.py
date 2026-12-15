import json

import pytest

from core.assistant import CUSTOM, PRESETS, TASK_DEFAULT, WritingAssistant, resolve_temperature
from core.formatter import (FORMATS, extract_hashtags, format_output, parse_email,
                            parse_social_variations, social_report, strip_markdown)
from core.providers import LLMProvider, ProviderError, clamp_temperature, get_provider
from core.templates import REGISTRY, InputField, PromptTemplate, get_template, register


class FakeProvider(LLMProvider):
    """Mocked provider: records calls, makes no network requests."""

    name = "fake"
    label = "Fake"
    max_temperature = 1.5

    def __init__(self, text="# Title\n\nBody"):
        super().__init__("key", "fake-model")
        self.text = text
        self.calls = []

    def _generate(self, system_prompt, user_prompt, temperature, max_tokens):
        self.calls.append((system_prompt, user_prompt, temperature, max_tokens))
        return self.text

    def _stream(self, system_prompt, user_prompt, temperature, max_tokens):
        self.calls.append((system_prompt, user_prompt, temperature, max_tokens))
        yield from self.text.split(" ")


# ---- templates
def test_blog_prompt_contains_inputs():
    system, user = get_template("blog").build(
        {"topic": "Sleep", "audience": "Students", "tone": "Friendly", "word_count": 500,
         "keywords": "rest, focus", "outline": "Intro\nTips"})
    assert "Sleep" in user and "Students" in user and "500" in user
    assert "rest, focus" in user and "Tips" in user
    assert "Markdown" in system


def test_missing_required_field_raises():
    with pytest.raises(ValueError, match="Topic"):
        get_template("blog").build({"topic": "  ", "audience": "x"})


def test_social_prompt_respects_platform_limit():
    _, user = get_template("social").build({"platform": "Twitter/X", "topic": "Launch"})
    assert "280" in user


def test_email_and_code_prompts():
    _, email = get_template("email").build({"purpose": "Ask for time", "recipient": "Sam"})
    assert "Ask for time" in email and "Sam" in email
    _, code = get_template("code").build({"code": "print(1)", "include_improved": True})
    assert "print(1)" in code and "Improved version" in code


def test_new_template_needs_only_registry_entry():
    register(PromptTemplate(
        key="haiku", label="Haiku", subtitle="Haiku", system_prompt="Write a haiku.",
        fields=(InputField("theme", "Theme", required=True),),
        build_user_prompt=lambda v: f"Theme: {v['theme']}"))
    try:
        assert get_template("haiku").build({"theme": "rain"})[1] == "Theme: rain"
    finally:
        REGISTRY.pop("haiku")


# ---- temperature
def test_clamp_temperature():
    assert clamp_temperature(-1) == 0.0
    assert clamp_temperature(5, 2.0) == 2.0
    assert clamp_temperature(0.7) == 0.7
    assert clamp_temperature("abc") == 0.7
    assert clamp_temperature(float("nan")) == 0.7


def test_provider_clamps_per_provider():
    provider = FakeProvider()
    provider.generate("s", "u", temperature=9)
    assert provider.calls[0][2] == 1.5


def test_resolve_temperature():
    assert resolve_temperature("Precise", 0.9, 0.5) == PRESETS["Precise"]
    assert resolve_temperature(CUSTOM, 0.33, 0.5) == 0.33
    assert resolve_temperature(TASK_DEFAULT, 0.33, 0.5) == 0.5


# ---- formatter
RAW_BLOG = "# My Title\n\nIntro **bold**.\n\n## Part One\nText [link](http://x.com)\n\n## Conclusion\nDone"


def test_markdown_and_plain():
    assert format_output(RAW_BLOG, "blog", "Markdown").text == RAW_BLOG
    plain = format_output(RAW_BLOG, "blog", "Plain Text").text
    assert "#" not in plain and "**" not in plain and "link (http://x.com)" in plain


def test_html_output():
    out = format_output(RAW_BLOG, "blog", "HTML")
    assert out.extension == "html" and "<h1>My Title</h1>" in out.text and "<title>My Title</title>" in out.text


def test_json_blog_and_email():
    blog = json.loads(format_output(RAW_BLOG, "blog", "JSON").text)
    assert blog["title"] == "My Title" and [s["heading"] for s in blog["sections"]] == ["Part One", "Conclusion"]
    email = json.loads(format_output("Subject: Hi\n\nHello there", "email", "JSON").text)
    assert email["subject"] == "Hi" and email["body"] == "Hello there"
    assert parse_email("no subject here")["subject"] == ""


SOCIAL_RAW = "### Variation 1\nShort one #Tag1\n\n### Variation 2\n" + "x" * 300 + "\n\n### Variation 3\nThird"


def test_social_variations_hashtags_and_limit_flag():
    assert len(parse_social_variations(SOCIAL_RAW)) == 3
    assert extract_hashtags("Hi #One and #Two") == ["#One", "#Two"]
    report = social_report(SOCIAL_RAW, "Twitter/X")
    assert [r["over_limit"] for r in report] == [False, True, False]
    data = json.loads(format_output(SOCIAL_RAW, "social", "JSON", {"platform": "Twitter/X"}).text)
    assert data["variations"][0]["hashtags"] == ["#Tag1"]


def test_unknown_format_raises():
    with pytest.raises(ValueError):
        format_output("x", "blog", "PDF")
    assert set(FORMATS) == {"Markdown", "Plain Text", "HTML", "JSON"}


def test_strip_markdown_keeps_code():
    assert strip_markdown("```python\nprint(1)\n```").startswith("print(1)")


# ---- assistant + providers
def test_assistant_generate_and_stream():
    provider = FakeProvider("hello brave world")
    assistant = WritingAssistant(provider)
    inputs = {"topic": "T", "audience": "A"}
    assert assistant.generate_raw("blog", inputs, 0.5) == "hello brave world"
    assert "".join(assistant.stream_raw("blog", inputs, 0.5)) == "hellobraveworld"
    assert provider.calls[0][3] == get_template("blog").max_tokens


def test_empty_response_is_friendly_error():
    with pytest.raises(ProviderError, match="empty"):
        FakeProvider("   ").generate("s", "u")


def test_missing_api_key_message():
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        get_provider("gemini", env={})
    assert get_provider("demo", env={}).name == "demo"
    assert get_provider("openai", env={"OPENAI_API_KEY": "k", "OPENAI_MODEL": "m1"}).model == "m1"


def test_sdk_errors_are_translated():
    class Boom(FakeProvider):
        def __init__(self, exc):
            super().__init__()
            self.exc = exc

        def _generate(self, *a):
            raise self.exc

    with pytest.raises(ProviderError, match="rate or quota"):
        Boom(RuntimeError("429 RESOURCE_EXHAUSTED")).generate("s", "u")
    with pytest.raises(ProviderError, match="too long"):
        Boom(TimeoutError("timed out")).generate("s", "u")
    with pytest.raises(ProviderError, match="API key"):
        Boom(RuntimeError("401 Unauthorized")).generate("s", "u")
