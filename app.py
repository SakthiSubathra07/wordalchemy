"""WordAlchemy: Streamlit UI."""
from __future__ import annotations

import os
import uuid
from datetime import datetime
from typing import Any, Dict

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from branding import (APP_NAME, GENERATE_LABEL, PAGE_ICON, REGENERATE_LABEL, SPINNER_TEXT,
                      TAGLINE, TASK_BRANDING, TEMPERATURE_HELP)
from core.assistant import CUSTOM, PRESET_CHOICES, TASK_DEFAULT, WritingAssistant, resolve_temperature
from core.formatter import FORMATS, count_chars, count_words, social_report, strip_markdown
from core.providers import PROVIDERS, ProviderError, default_model, get_provider
from core.templates import InputField, PromptTemplate, get_template, list_templates

load_dotenv()
st.set_page_config(page_title=APP_NAME, page_icon=PAGE_ICON, layout="wide")

st.markdown(
    """<style>
    .block-container {padding-top: 2rem; max-width: 1100px;}
    h1 {letter-spacing: .5px;}
    .wa-tagline {color: #E0B84A; font-style: italic; margin-top: -0.6rem; margin-bottom: 1rem;}
    </style>""",
    unsafe_allow_html=True,
)

for key, value in (("history", []), ("current", None), ("pending", None)):
    st.session_state.setdefault(key, value)


# ------------------------------------------------------------------ sidebar
def sidebar_settings() -> Dict[str, Any]:
    """Render sidebar controls and return the chosen settings."""
    sb = st.sidebar
    sb.title(f"{PAGE_ICON} {APP_NAME}")
    names = list(PROVIDERS)
    env_default = os.getenv("DEFAULT_PROVIDER", "gemini").lower()
    index = names.index(env_default) if env_default in names else 0
    provider = sb.selectbox("Provider", names, index=index,
                            format_func=lambda n: PROVIDERS[n].label)
    model = sb.text_input("Model", value=default_model(provider), key=f"model_{provider}",
                          disabled=(provider == "demo"),
                          help="Defaults come from GEMINI_MODEL / OPENAI_MODEL in your .env.")
    preset = sb.radio("Creativity", PRESET_CHOICES, horizontal=False, help=TEMPERATURE_HELP,
                      captions=["Best setting for the chosen task", "0.2", "0.7", "1.0", "Pick your own"])
    custom = sb.slider("Custom temperature", 0.0, 1.0, 0.7, 0.05,
                       disabled=(preset != CUSTOM), help=TEMPERATURE_HELP)
    fmt = sb.selectbox("Output format", FORMATS)
    return {"provider": provider, "model": model, "preset": preset, "custom": custom, "format": fmt}


# --------------------------------------------------------------- task forms
def render_field(task_key: str, f: InputField) -> Any:
    """Render one input control and return its value."""
    k = f"{task_key}__{f.name}"
    if f.kind == "textarea":
        return st.text_area(f.label, value=f.default or "", help=f.help, key=k,
                            placeholder=f.placeholder, height=110)
    if f.kind == "code":
        return st.text_area(f.label, value=f.default or "", help=f.help, key=k,
                            placeholder=f.placeholder, height=260)
    if f.kind == "select":
        return st.selectbox(f.label, f.options, index=f.options.index(f.default)
                            if f.default in f.options else 0, help=f.help, key=k)
    if f.kind == "number":
        return st.number_input(f.label, min_value=f.min_value, max_value=f.max_value,
                               value=f.default, step=f.step, help=f.help, key=k)
    if f.kind == "checkbox":
        return st.checkbox(f.label, value=bool(f.default), help=f.help, key=k)
    return st.text_input(f.label, value=f.default or "", help=f.help, key=k,
                         placeholder=f.placeholder)


def render_task_form(template: PromptTemplate, settings: Dict[str, Any]) -> None:
    """Render a task's form; on submit, queue a generation request."""
    with st.form(f"form_{template.key}"):
        values = {f.name: render_field(template.key, f) for f in template.fields}
        submitted = st.form_submit_button(GENERATE_LABEL, type="primary")
    if not submitted:
        return
    try:
        cleaned = template.validate(values)
    except ValueError as exc:
        st.error(str(exc))
        return
    temperature = resolve_temperature(settings["preset"], settings["custom"],
                                      template.default_temperature)
    st.session_state.pending = {
        "task": template.key, "inputs": cleaned, "provider": settings["provider"],
        "model": settings["model"], "temperature": temperature,
    }


# --------------------------------------------------------------- generation
def run_pending() -> None:
    """Stream a queued request, then store it as the current result."""
    request = st.session_state.pending
    if not request:
        return
    st.session_state.pending = None
    try:
        assistant = WritingAssistant(get_provider(request["provider"], request["model"]))
        chunks: list[str] = []

        def stream():
            for chunk in assistant.stream_raw(request["task"], request["inputs"],
                                              request["temperature"]):
                chunks.append(chunk)
                yield chunk

        with st.spinner(SPINNER_TEXT), st.container(border=True):
            st.write_stream(stream())
    except (ProviderError, ValueError) as exc:
        st.error(str(exc))
        return
    entry = {
        "id": uuid.uuid4().hex[:8], "time": datetime.now().strftime("%H:%M:%S"),
        "request": request, "raw": "".join(chunks).strip(),
    }
    st.session_state.history.insert(0, entry)
    st.session_state.current = entry
    st.rerun()


# ------------------------------------------------------------------- output
def render_output(entry: Dict[str, Any], fmt: str) -> None:
    """Show the current result with counts, preview, copy and download."""
    req = entry["request"]
    raw = entry["raw"]
    template = get_template(req["task"])
    result = WritingAssistant.render(raw, req["task"], fmt, req["inputs"])
    plain = strip_markdown(raw)
    brand_name = TASK_BRANDING.get(template.key, (template.label,))[0]

    st.subheader(brand_name)
    cols = st.columns(4)
    cols[0].metric("Words", count_words(plain))
    cols[1].metric("Characters", count_chars(plain))
    cols[2].metric("Temperature", f"{req['temperature']:.2f}")
    cols[3].metric("Model", req["model"] if req["provider"] != "demo" else "demo")

    if req["task"] == "social":
        platform = req["inputs"].get("platform")
        for row in social_report(raw, platform):
            if row["over_limit"]:
                st.warning(f"Variation {row['variation']} has {row['characters']} characters, "
                           f"over the {platform} limit of {row['limit']}.")
            elif row["limit"]:
                st.caption(f"Variation {row['variation']}: {row['characters']} / {row['limit']} characters")

    with st.container(border=True):
        if fmt == "Markdown":
            st.markdown(raw)
        elif fmt == "Plain Text":
            st.text(result.text)
        elif fmt == "HTML":
            components.html(result.text, height=520, scrolling=True)
        else:
            st.json(result.text)

    st.caption(f"Copy-ready {fmt} (use the copy icon at the top right of the block):")
    st.code(result.text, language=result.language, wrap_lines=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    left, right, _ = st.columns([1, 1, 3])
    left.download_button("Download", result.text, file_name=f"wordalchemy_{req['task']}_{stamp}.{result.extension}",
                         mime=result.mime)
    if right.button(REGENERATE_LABEL):
        st.session_state.pending = dict(req)
        st.rerun()


def render_history() -> None:
    """Session history in the sidebar."""
    history = st.session_state.history
    with st.sidebar.expander(f"History ({len(history)})"):
        if not history:
            st.caption("Generations from this session appear here.")
        for entry in history[:20]:
            task = TASK_BRANDING.get(entry["request"]["task"], (entry["request"]["task"],))[0]
            if st.button(f"{entry['time']} - {task}", key=f"hist_{entry['id']}"):
                st.session_state.current = entry
                st.rerun()


# --------------------------------------------------------------------- main
def main() -> None:
    settings = sidebar_settings()
    render_history()

    st.title(APP_NAME)
    st.markdown(f"<div class='wa-tagline'>{TAGLINE}</div>", unsafe_allow_html=True)

    templates = list_templates()
    tab_names = [TASK_BRANDING.get(t.key, (t.label, t.subtitle))[0] for t in templates]
    for tab, template in zip(st.tabs(tab_names), templates):
        with tab:
            st.caption(TASK_BRANDING.get(template.key, (template.label, template.subtitle))[1])
            render_task_form(template, settings)

    run_pending()
    if st.session_state.current:
        render_output(st.session_state.current, settings["format"])


main()
