# WordAlchemy

*Turn raw ideas into polished words.*

WordAlchemy is a Streamlit writing assistant that uses Gemini (default) or OpenAI with a dedicated prompt template for each kind of writing.

## Features

| Tab | Task | Output |
|---|---|---|
| Blog Brew | Blog writing | Title, intro, headed sections, conclusion |
| Email Elixir | Email drafting | Subject line and body |
| Code Decoder | Code explanation | Overview, walkthrough, complexity and pitfalls, optional improved version |
| Social Spark | Social media posts | 3 variations, with platform character-limit checks |

- **Temperature controls:** Task default, Precise (0.2), Balanced (0.7), Creative (1.0), or a custom slider. Each provider clamps to its own supported range.
- **Output formats:** Markdown, Plain Text, HTML, JSON, with a copy button, download button, and word/character counts.
- **Streaming**, a "Transmute Again" button, and an in-memory session history.
- **Demo provider:** try the full interface offline without an API key.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # Windows: copy .env.example .env
```

Edit `.env` and add `GEMINI_API_KEY` and/or `OPENAI_API_KEY`. Never commit `.env`.

## Run

```bash
streamlit run app.py
```

## Test

```bash
python -m pytest
```

Tests use a mocked provider, so they need no API keys or network access.

## Add a new template

Create a `PromptTemplate` in `core/templates.py` and register it:

```python
register(PromptTemplate(
    key="haiku", label="Haiku", subtitle="Haiku writing",
    system_prompt="You write haiku. Output only the poem.",
    fields=(InputField("theme", "Theme", required=True),),
    build_user_prompt=lambda v: f"Theme: {v['theme']}",
    default_temperature=0.9,
))
```

It appears as a new tab automatically. Optionally add a friendly name in `branding.TASK_BRANDING`.

## Project layout

```
app.py              Streamlit UI
branding.py         names, tagline, button labels
core/providers.py   Gemini, OpenAI, Demo providers + friendly errors
core/templates.py   prompt templates and registry
core/formatter.py   Markdown / Plain / HTML / JSON output
core/assistant.py   templates + provider + formatter
tests/              pytest suite with a mocked provider
```
