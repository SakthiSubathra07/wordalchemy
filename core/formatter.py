"""Turn the model's canonical Markdown output into Markdown, plain text, HTML or JSON."""
from __future__ import annotations

import html
import json
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from core.templates import PLATFORM_LIMITS

FORMATS = ("Markdown", "Plain Text", "HTML", "JSON")


@dataclass(frozen=True)
class FormattedOutput:
    """Formatted text plus metadata for download and display."""

    text: str
    extension: str
    mime: str
    language: Optional[str]  # for syntax highlighting


def count_words(text: str) -> int:
    """Number of whitespace-separated words."""
    return len(text.split())


def count_chars(text: str) -> int:
    """Number of characters."""
    return len(text)


def strip_markdown(text: str) -> str:
    """Remove common Markdown syntax, keeping the readable text."""
    out = re.sub(r"^```[^\n]*\n?", "", text, flags=re.MULTILINE)
    out = re.sub(r"^#{1,6}\s*", "", out, flags=re.MULTILINE)
    out = re.sub(r"\*\*(.+?)\*\*", r"\1", out)
    out = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"\1", out)
    out = re.sub(r"`([^`]+)`", r"\1", out)
    out = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", out)
    return out.strip()


def markdown_to_html(text: str, title: str = "WordAlchemy output") -> str:
    """Convert Markdown to a standalone HTML document."""
    try:
        import markdown

        body = markdown.markdown(text, extensions=["fenced_code", "tables", "nl2br"])
    except ImportError:  # minimal fallback
        body = "".join(f"<p>{html.escape(p)}</p>" for p in text.split("\n\n"))
    return (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
        f"<title>{html.escape(title)}</title>\n"
        "<style>body{font-family:Georgia,serif;max-width:720px;margin:2rem auto;padding:0 1rem;"
        "line-height:1.6}pre{background:#f4f1f8;padding:1rem;overflow:auto}</style>\n"
        f"</head>\n<body>\n{body}\n</body>\n</html>\n"
    )


def extract_title(raw: str) -> str:
    """First ``# `` heading, else empty string."""
    match = re.search(r"^#\s+(.+)$", raw, flags=re.MULTILINE)
    return match.group(1).strip() if match else ""


def parse_sections(raw: str) -> List[Dict[str, str]]:
    """Split on ``## `` headings into ``[{heading, content}]``."""
    parts = re.split(r"^##\s+(.+)$", raw, flags=re.MULTILINE)
    return [{"heading": parts[i].strip(), "content": parts[i + 1].strip()}
            for i in range(1, len(parts) - 1, 2)]


def parse_email(raw: str) -> Dict[str, str]:
    """Split ``Subject: ...`` from the body."""
    match = re.match(r"\s*Subject:\s*(.+?)\s*\n(.*)", raw, flags=re.DOTALL | re.IGNORECASE)
    if match:
        return {"subject": match.group(1).strip(), "body": match.group(2).strip()}
    return {"subject": "", "body": raw.strip()}


def parse_social_variations(raw: str) -> List[str]:
    """Split output into the text of each ``### Variation N`` block."""
    parts = re.split(r"^#{2,4}\s*Variation\s*\d+.*$", raw, flags=re.MULTILINE | re.IGNORECASE)
    variations = [p.strip() for p in parts[1:] if p.strip()]
    return variations or [raw.strip()]


def extract_hashtags(text: str) -> List[str]:
    """All ``#hashtags`` in ``text``."""
    return re.findall(r"(?<!\w)#[A-Za-z]\w*", text)


def social_report(raw: str, platform: Optional[str]) -> List[Dict[str, Any]]:
    """Per-variation length vs the platform limit."""
    limit = PLATFORM_LIMITS.get(platform or "")
    report = []
    for i, text in enumerate(parse_social_variations(raw), start=1):
        length = count_chars(text)
        report.append({
            "variation": i, "text": text, "characters": length, "limit": limit,
            "over_limit": bool(limit and length > limit),
        })
    return report


def to_structured(raw: str, task_key: str, inputs: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Structured fields for the JSON format."""
    inputs = inputs or {}
    if task_key == "blog":
        return {"task": task_key, "title": extract_title(raw), "sections": parse_sections(raw),
                "body": raw.strip()}
    if task_key == "email":
        return {"task": task_key, **parse_email(raw)}
    if task_key == "social":
        platform = inputs.get("platform")
        variations = [{"text": r["text"], "hashtags": extract_hashtags(r["text"]),
                       "characters": r["characters"], "limit": r["limit"],
                       "over_limit": r["over_limit"]} for r in social_report(raw, platform)]
        return {"task": task_key, "platform": platform, "variations": variations}
    if task_key == "code":
        return {"task": task_key, "language": inputs.get("language"),
                "level": inputs.get("level"), "sections": parse_sections(raw), "body": raw.strip()}
    return {"task": task_key, "title": extract_title(raw), "body": raw.strip()}


def format_output(raw: str, task_key: str, fmt: str,
                  inputs: Optional[Dict[str, Any]] = None) -> FormattedOutput:
    """Format ``raw`` model output as ``fmt`` (one of :data:`FORMATS`)."""
    if fmt == "Markdown":
        return FormattedOutput(raw.strip(), "md", "text/markdown", "markdown")
    if fmt == "Plain Text":
        return FormattedOutput(strip_markdown(raw), "txt", "text/plain", None)
    if fmt == "HTML":
        title = extract_title(raw) or parse_email(raw)["subject"] or "WordAlchemy output"
        return FormattedOutput(markdown_to_html(raw, title), "html", "text/html", "html")
    if fmt == "JSON":
        data = to_structured(raw, task_key, inputs)
        return FormattedOutput(json.dumps(data, indent=2, ensure_ascii=False), "json",
                               "application/json", "json")
    raise ValueError(f"Unknown format '{fmt}'. Choose one of: {', '.join(FORMATS)}.")
