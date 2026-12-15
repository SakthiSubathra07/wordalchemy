"""Prompt templates. Add a new task by registering a PromptTemplate in REGISTRY."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

PLATFORM_LIMITS: Dict[str, int] = {
    "Twitter/X": 280,
    "LinkedIn": 3000,
    "Instagram": 2200,
    "Facebook": 63206,
}
TONES = ["Professional", "Friendly", "Casual", "Witty", "Inspirational", "Authoritative"]


@dataclass(frozen=True)
class InputField:
    """One input control in a task's form."""

    name: str
    label: str
    kind: str = "text"  # text | textarea | code | select | number | checkbox
    required: bool = False
    default: Any = ""
    options: Tuple[str, ...] = ()
    help: Optional[str] = None
    placeholder: Optional[str] = None
    min_value: Optional[int] = None
    max_value: Optional[int] = None
    step: Optional[int] = None


@dataclass(frozen=True)
class PromptTemplate:
    """A task: system prompt, input fields and a user-prompt builder."""

    key: str
    label: str
    subtitle: str
    system_prompt: str
    fields: Tuple[InputField, ...]
    build_user_prompt: Callable[[Dict[str, Any]], str]
    default_temperature: float = 0.7
    max_tokens: int = 2048

    def validate(self, inputs: Dict[str, Any]) -> Dict[str, Any]:
        """Fill defaults, trim text and raise ``ValueError`` listing missing required fields."""
        cleaned: Dict[str, Any] = {}
        missing: List[str] = []
        for f in self.fields:
            value = inputs.get(f.name, f.default)
            if isinstance(value, str):
                value = value.strip()
            if f.required and (value is None or value == ""):
                missing.append(f.label)
            cleaned[f.name] = value
        if missing:
            raise ValueError("Please fill in: " + ", ".join(missing))
        return cleaned

    def build(self, inputs: Dict[str, Any]) -> Tuple[str, str]:
        """Return ``(system_prompt, user_prompt)`` for validated inputs."""
        cleaned = self.validate(inputs)
        return self.system_prompt, self.build_user_prompt(cleaned)


# ---------------------------------------------------------------- blog
def _blog_prompt(v: Dict[str, Any]) -> str:
    lines = [
        f"Write a blog post about: {v['topic']}",
        f"Target audience: {v['audience']}",
        f"Tone: {v['tone']}",
        f"Target length: about {v['word_count']} words",
    ]
    if v.get("keywords"):
        lines.append(f"Include these keywords naturally: {v['keywords']}")
    if v.get("outline"):
        lines.append("Follow this outline:\n" + v["outline"])
    return "\n".join(lines)


BLOG = PromptTemplate(
    key="blog",
    label="Blog Writing",
    subtitle="Blog writing",
    system_prompt=(
        "You are an experienced blog writer and editor. Write original, engaging, well-structured "
        "blog posts. Format strictly in Markdown: start with a single '# ' title, then a short "
        "introduction, then sections with '## ' headings, and end with a '## Conclusion' section. "
        "Match the requested tone, audience and length. Do not add commentary outside the post."
    ),
    fields=(
        InputField("topic", "Topic", required=True, placeholder="e.g. Remote work habits that last"),
        InputField("audience", "Target audience", required=True, default="General readers"),
        InputField("tone", "Tone", "select", default="Friendly", options=tuple(TONES)),
        InputField("word_count", "Word count", "number", default=600, min_value=100,
                   max_value=3000, step=50),
        InputField("keywords", "Keywords (comma separated)", placeholder="productivity, focus"),
        InputField("outline", "Outline (optional)", "textarea"),
    ),
    build_user_prompt=_blog_prompt,
    default_temperature=0.8,
    max_tokens=4096,
)

# --------------------------------------------------------------- email
EMAIL_LENGTHS = {
    "Short": "under 100 words",
    "Medium": "100 to 200 words",
    "Long": "200 to 350 words",
}


def _email_prompt(v: Dict[str, Any]) -> str:
    lines = [
        f"Purpose of the email: {v['purpose']}",
        f"Recipient: {v['recipient']}",
        f"Tone: {v['tone']}",
        f"Length: {EMAIL_LENGTHS.get(v['length'], v['length'])}",
    ]
    if v.get("key_points"):
        lines.append("Key points to include:\n" + v["key_points"])
    return "\n".join(lines)


EMAIL = PromptTemplate(
    key="email",
    label="Email Drafting",
    subtitle="Email drafting",
    system_prompt=(
        "You are a professional email writer. Draft clear, courteous emails that get a response. "
        "Output format: the first line is 'Subject: <subject line>', then a blank line, then the "
        "email body with a greeting and sign-off. Output nothing else: no explanations, no markdown "
        "formatting."
    ),
    fields=(
        InputField("purpose", "Purpose", "textarea", required=True,
                   placeholder="e.g. Ask for a deadline extension on the report"),
        InputField("recipient", "Recipient", required=True, placeholder="e.g. My manager, Priya"),
        InputField("tone", "Tone", "select", default="Formal",
                   options=("Formal", "Friendly", "Assertive", "Apologetic")),
        InputField("key_points", "Key points", "textarea"),
        InputField("length", "Length", "select", default="Medium", options=tuple(EMAIL_LENGTHS)),
    ),
    build_user_prompt=_email_prompt,
    default_temperature=0.5,
)

# ---------------------------------------------------------------- code
def _code_prompt(v: Dict[str, Any]) -> str:
    lines = [
        f"Language: {v['language']}",
        f"Explanation level: {v['level']}",
        "Code to explain:",
        f"```{str(v['language']).lower()}\n{v['code']}\n```",
    ]
    if v.get("include_improved"):
        lines.append("Include an '## Improved version' section with a better version of the code.")
    else:
        lines.append("Do not include an improved version.")
    return "\n".join(lines)


CODE = PromptTemplate(
    key="code",
    label="Code Explanation",
    subtitle="Code explanation",
    system_prompt=(
        "You are a patient senior engineer who explains code clearly. Respond in Markdown with these "
        "sections using '## ' headings: Overview, Walkthrough (line by line or block by block), "
        "Complexity and pitfalls. Put all code in fenced code blocks with a language tag. Adapt "
        "vocabulary and depth to the requested level, and never invent behavior the code doesn't have."
    ),
    fields=(
        InputField("code", "Code", "code", required=True, placeholder="Paste your code here"),
        InputField("language", "Language", "select", default="Python",
                   options=("Python", "JavaScript", "TypeScript", "Java", "C", "C++", "C#", "Go",
                            "Rust", "SQL", "HTML/CSS", "Other")),
        InputField("level", "Explanation level", "select", default="Beginner",
                   options=("Beginner", "Intermediate", "Expert")),
        InputField("include_improved", "Include an improved version", "checkbox", default=False),
    ),
    build_user_prompt=_code_prompt,
    default_temperature=0.2,
    max_tokens=3072,
)

# -------------------------------------------------------------- social
def _social_prompt(v: Dict[str, Any]) -> str:
    platform = v["platform"]
    limit = PLATFORM_LIMITS.get(platform)
    lines = [
        f"Platform: {platform}",
        f"Topic: {v['topic']}",
        f"Tone: {v['tone']}",
        "Hashtags: " + ("include relevant hashtags" if v.get("use_hashtags") else "do not use hashtags"),
        "Emojis: " + ("use them sparingly" if v.get("use_emoji") else "do not use emojis"),
    ]
    if limit:
        lines.append(f"Each variation must be at most {limit} characters, counting hashtags and emojis.")
    return "\n".join(lines)


SOCIAL = PromptTemplate(
    key="social",
    label="Social Media Posts",
    subtitle="Social media posts",
    system_prompt=(
        "You are a social media copywriter who writes native-feeling posts for each platform. Write "
        "exactly 3 distinct variations. Format: a line '### Variation 1' followed by the post text, "
        "then '### Variation 2', then '### Variation 3'. Output only the posts. Respect the platform's "
        "character limit and conventions."
    ),
    fields=(
        InputField("platform", "Platform", "select", default="LinkedIn", options=tuple(PLATFORM_LIMITS)),
        InputField("topic", "Topic", "textarea", required=True,
                   placeholder="e.g. Launching our new productivity app"),
        InputField("tone", "Tone", "select", default="Friendly", options=tuple(TONES)),
        InputField("use_hashtags", "Include hashtags", "checkbox", default=True),
        InputField("use_emoji", "Include emojis", "checkbox", default=True),
    ),
    build_user_prompt=_social_prompt,
    default_temperature=0.9,
    max_tokens=1536,
)

# ------------------------------------------------------------ registry
REGISTRY: Dict[str, PromptTemplate] = {}


def register(template: PromptTemplate) -> PromptTemplate:
    """Add (or replace) a template in the registry."""
    REGISTRY[template.key] = template
    return template


for _t in (BLOG, EMAIL, CODE, SOCIAL):
    register(_t)


def get_template(key: str) -> PromptTemplate:
    """Look up a template by key, raising ``KeyError`` with a helpful message."""
    try:
        return REGISTRY[key]
    except KeyError:
        raise KeyError(f"Unknown task '{key}'. Available: {', '.join(REGISTRY)}") from None


def list_templates() -> List[PromptTemplate]:
    """All registered templates in registration order."""
    return list(REGISTRY.values())
