"""Branding constants for WordAlchemy. Change names and labels here only."""

APP_NAME = "WordAlchemy"
TAGLINE = "Turn raw ideas into polished words."
PAGE_ICON = "⚗️"

GENERATE_LABEL = "Transmute"
REGENERATE_LABEL = "Transmute Again"
SPINNER_TEXT = "Brewing your words..."

# task key -> (display name, plain subtitle)
TASK_BRANDING = {
    "blog": ("Blog Brew", "Blog writing"),
    "email": ("Email Elixir", "Email drafting"),
    "code": ("Code Decoder", "Code explanation"),
    "social": ("Social Spark", "Social media posts"),
}

TEMPERATURE_HELP = (
    "Temperature controls how adventurous the writing is. Low values (0.0-0.3) give "
    "focused, predictable text. Higher values (0.8-1.0) give more varied, creative text."
)
