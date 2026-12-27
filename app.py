"""
AI Research Studio — Beautiful Streamlit Frontend for Single-Agent CrewAI Research.
"""

from __future__ import annotations

import html
import os
import re
from datetime import datetime
from typing import Dict, List

import streamlit as st
from dotenv import load_dotenv

from research_agent import DEPTH_CONFIG, GEMINI_MODELS, run_research

# Load local .env if present (ignored safely in Streamlit Cloud)
load_dotenv()

st.set_page_config(
    page_title="AI Research Studio • CrewAI + Gemini Helium",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------------------------
# Custom CSS — Modern Dark Glass Research Studio
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background:
        radial-gradient(circle at 12% 8%, rgba(56, 189, 248, 0.14), transparent 36%),
        radial-gradient(circle at 88% 12%, rgba(99, 102, 241, 0.15), transparent 38%),
        #0B1120;
}

/* Tighten main container width for crisp reading */
.block-container {
    max-width: 1040px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Hero Banner */
.hero-wrap {
    padding: 1.75rem 1.75rem 1.5rem 1.75rem;
    border-radius: 20px;
    background: linear-gradient(135deg, rgba(17, 24, 39, 0.90), rgba(15, 23, 42, 0.72));
    border: 1px solid rgba(148, 163, 184, 0.16);
    box-shadow: 0 20px 50px rgba(0, 0, 0, 0.32);
    margin-bottom: 1.25rem;
}

.hero-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.28rem 0.75rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    color: #7DD3FC;
    background: rgba(56, 189, 248, 0.12);
    border: 1px solid rgba(56, 189, 248, 0.28);
    margin-bottom: 0.85rem;
}

.hero-title {
    margin: 0;
    font-size: clamp(1.85rem, 3.2vw, 2.5rem);
    font-weight: 800;
    letter-spacing: -0.03em;
    line-height: 1.15;
    background: linear-gradient(90deg, #F8FAFC 0%, #BAE6FD 48%, #A5B4FC 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-sub {
    margin-top: 0.6rem;
    margin-bottom: 0;
    font-size: 1rem;
    line-height: 1.55;
    color: #94A3B8;
    max-width: 680px;
}

/* Status Pill */
.status-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    padding: 0.32rem 0.7rem;
    border-radius: 999px;
    font-size: 0.78rem;
    font-weight: 600;
    margin-bottom: 0.6rem;
}
.pill-ok {
    color: #6EE7B7;
    background: rgba(16, 185, 129, 0.13);
    border: 1px solid rgba(16, 185, 129, 0.30);
}
.pill-warn {
    color: #FCD34D;
    background: rgba(245, 158, 11, 0.13);
    border: 1px solid rgba(245, 158, 11, 0.30);
}
.pill-info {
    color: #93C5FD;
    background: rgba(59, 130, 246, 0.14);
    border: 1px solid rgba(59, 130, 246, 0.28);
}

/* Metadata Chips */
.meta-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
    gap: 0.75rem;
    margin: 0.5rem 0 1rem 0;
}
.meta-card {
    background: rgba(17, 24, 39, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 0.85rem 1rem;
}
.meta-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    font-weight: 600;
    margin-bottom: 0.22rem;
}
.meta-value {
    font-size: 0.98rem;
    color: #F8FAFC;
    font-weight: 700;
}

/* Sidebar refinement */
section[data-testid="stSidebar"] {
    background: rgba(10, 15, 29, 0.95);
    border-right: 1px solid rgba(148, 163, 184, 0.12);
}

/* Fallback chain mini list */
.chain-item {
    display: flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.82rem;
    color: #CBD5E1;
    padding: 0.25rem 0;
}
.chain-num {
    width: 19px;
    height: 19px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    border-radius: 50%;
    font-size: 0.7rem;
    font-weight: 700;
    background: rgba(56, 189, 248, 0.18);
    color: #7DD3FC;
    flex-shrink: 0;
}

/* Primary Buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0EA5E9 0%, #6366F1 100%);
    border: none;
    color: #FFFFFF;
    font-weight: 600;
    border-radius: 12px;
    padding: 0.62rem 1.25rem;
    transition: transform 0.15s ease, box-shadow 0.2s ease, opacity 0.15s ease;
    box-shadow: 0 8px 24px rgba(14, 165, 233, 0.26);
}
div.stButton > button[kind="primary"]:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 28px rgba(99, 102, 241, 0.34);
    opacity: 0.96;
}

/* Secondary & example chip buttons */
div.stButton > button[kind="secondary"],
div.stDownloadButton > button {
    border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, 0.22);
    background: rgba(30, 41, 59, 0.6);
    color: #E2E8F0;
    font-weight: 500;
    transition: border-color 0.15s ease, background 0.15s ease;
}
div.stButton > button[kind="secondary"]:hover,
div.stDownloadButton > button:hover {
    border-color: rgba(56, 189, 248, 0.55);
    background: rgba(56, 189, 248, 0.12);
    color: #F8FAFC;
}

/* Text input Polish */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    border-radius: 12px;
    background: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.24);
    color: #F8FAFC;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #38BDF8;
    box-shadow: 0 0 0 1px rgba(56, 189, 248, 0.35);
}

/* Generated report readability */
[data-testid="stVerticalBlockBorderWrapper"] {
    border-radius: 16px !important;
    border-color: rgba(148, 163, 184, 0.18) !important;
    background: rgba(15, 23, 42, 0.72);
}

/* Hide default Streamlit footer */
footer { visibility: hidden; }

/* Small subtle bottom note */
.studio-footer {
    text-align: center;
    font-size: 0.78rem;
    color: #64748B;
    margin-top: 2rem;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Helpers & Session State
# ---------------------------------------------------------------------------
def get_secret_api_key() -> str:
    """Safely read GEMINI_API_KEY from Streamlit Secrets or local environment."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", "")
        if secret_key:
            return str(secret_key).strip()
    except Exception:
        pass
    return os.getenv("GEMINI_API_KEY", "").strip()


def slugify(text: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9]+", "-", text.lower()).strip("-")
    return (clean[:50] or "research-report")


def init_state() -> None:
    defaults = {
        "history": [],
        "current_result": None,
        "topic_box": "",
        "trigger_sample": False,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


init_state()


# ---------------------------------------------------------------------------
# Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Studio Settings")

    env_key = get_secret_api_key()
    user_key = st.text_input(
        "Gemini API Key",
        type="password",
        placeholder="Paste AIza... key (optional if set in Secrets)",
        help="Get a free key from Google AI Studio. Stored only in your active browser session.",
    ).strip()

    active_api_key = user_key or env_key

    if active_api_key:
        source_label = "Custom session key" if user_key else "Connected via Secrets / .env"
        st.markdown(
            f'<div class="status-pill pill-ok">● API Ready &nbsp;•&nbsp; {html.escape(source_label)}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="status-pill pill-warn">● Add Gemini API Key</div>',
            unsafe_allow_html=True,
        )
        st.caption("[Get a free Gemini API key →](https://aistudio.google.com/apikey)")

    st.divider()

    # Model & Auto-Fallback Selection
    st.markdown("#### 🧠 Gemini Model & Fallback")
    model_labels = [m["label"] for m in GEMINI_MODELS]
    selected_label = st.selectbox(
        "Primary model",
        options=model_labels,
        index=0,
        help="Gemini Helium is recommended for fast, high-quality research.",
    )
    selected_model = next(m for m in GEMINI_MODELS if m["label"] == selected_label)
    enable_fallback = st.toggle(
        "Auto-fallback when free limit hits",
        value=True,
        help="Automatically switches to another active free-tier Gemini model on 429/503 errors.",
    )

    if enable_fallback:
        ordered_chain = [selected_model] + [
            m for m in GEMINI_MODELS if m["id"] != selected_model["id"]
        ]
        chain_html = "".join(
            f'<div class="chain-item"><span class="chain-num">{i}</span>'
            f'<span>{html.escape(m["label"])}</span></div>'
            for i, m in enumerate(ordered_chain, start=1)
        )
        st.markdown(chain_html, unsafe_allow_html=True)

    st.divider()

    # Report Preferences
    st.markdown("#### 📄 Report Style")
    depth = st.selectbox(
        "Report depth",
        options=list(DEPTH_CONFIG.keys()),
        index=1,
    )
    audience = st.selectbox(
        "Tone / audience",
        options=["Beginner-Friendly", "General Reader", "Technical / Developer"],
        index=0,
    )

    # Session History
    history: List[Dict] = st.session_state["history"]
    if history:
        st.divider()
        st.markdown("#### 🕘 Recent Reports")
        for idx, item in enumerate(reversed(history)):
            short_title = item["topic"][:34] + ("..." if len(item["topic"]) > 34 else "")
            if st.button(
                f"📄 {short_title}",
                key=f"hist_{idx}",
                use_container_width=True,
            ):
                st.session_state["current_result"] = item
                st.rerun()

        if st.button("Clear History", use_container_width=True):
            st.session_state["history"] = []
            st.session_state["current_result"] = None
            st.rerun()


# ---------------------------------------------------------------------------
# Hero Section
# ---------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero-wrap">
        <div class="hero-badge">⚡ Single-Agent CrewAI &nbsp;•&nbsp; Free Web Search &nbsp;•&nbsp; Gemini Helium</div>
        <h1 class="hero-title">AI Research Studio</h1>
        <p class="hero-sub">
            Enter any topic and let an autonomous CrewAI researcher search the live web,
            verify facts, and craft a clean, source-backed report — with automatic fallback
            to backup Gemini models whenever free limits run hot.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Quick Example Topics
# ---------------------------------------------------------------------------
SAMPLE_TOPICS = [
    "Latest breakthroughs in solar battery storage 2026",
    "Best free AI agent frameworks for beginners",
    "How quantum error correction works simply",
    "Solid-state EV batteries vs lithium-ion",
]

st.caption("Try a quick topic:")
chip_cols = st.columns(len(SAMPLE_TOPICS))
for col, sample in zip(chip_cols, SAMPLE_TOPICS):
    with col:
        if st.button(sample, key=f"sample_{slugify(sample)}", use_container_width=True):
            st.session_state["topic_box"] = sample
            st.session_state["trigger_sample"] = True
            st.rerun()


# ---------------------------------------------------------------------------
# Search Input Form
# ---------------------------------------------------------------------------
with st.container(border=True):
    topic = st.text_area(
        "What would you like to research?",
        placeholder="Example: Compare the pros and cons of deploying Python apps on Streamlit Cloud vs Render...",
        height=88,
        key="topic_box",
    )

    action_left, action_right = st.columns([3, 1])
    with action_left:
        st.caption(
            f"Mode: **{depth}** • Audience: **{audience}** • "
            f"Primary: **{selected_model['label']}**"
            + (" (with auto-fallback)" if enable_fallback else "")
        )
    with action_right:
        run_clicked = st.button("🚀 Start Research", type="primary", use_container_width=True)


# ---------------------------------------------------------------------------
# Execute Research
# ---------------------------------------------------------------------------
should_run = run_clicked or st.session_state.pop("trigger_sample", False)

if should_run:
    if not topic.strip():
        st.warning("Please type a research topic first.")
    elif not active_api_key:
        st.error(
            "Please add your free **Gemini API Key** in the left sidebar "
            "(or configure `GEMINI_API_KEY` in Streamlit Secrets)."
        )
    else:
        with st.status("Initializing AI research agent...", expanded=True) as status:
            log_area = st.empty()
            logs: List[str] = []

            def on_status(message: str) -> None:
                logs.append(message)
                log_area.markdown("\n\n".join(f"• {m}" for m in logs))
                status.update(label=re.sub(r"\*", "", message), state="running")

            try:
                output = run_research(
                    topic=topic,
                    api_key=active_api_key,
                    primary_model_id=selected_model["id"],
                    enable_fallback=enable_fallback,
                    depth=depth,
                    audience=audience,
                    status_callback=on_status,
                )
                output["timestamp"] = datetime.now().strftime("%b %d, %Y • %I:%M %p")
                st.session_state["current_result"] = output
                st.session_state["history"].append(output)

                finish_note = (
                    f"Completed with {output['model_label']} (fallback used)"
                    if output["used_fallback"]
                    else f"Completed with {output['model_label']}"
                )
                status.update(label=finish_note, state="complete", expanded=False)

            except Exception as exc:
                status.update(label="Research could not finish", state="error", expanded=True)
                st.error(str(exc))


# ---------------------------------------------------------------------------
# Render Generated Report
# ---------------------------------------------------------------------------
result = st.session_state.get("current_result")

if result:
    st.markdown("### 📑 Research Output")

    if result.get("used_fallback"):
        st.markdown(
            f'<div class="status-pill pill-info">⇄ Auto-fallback activated: completed smoothly using <b>{html.escape(result["model_label"])}</b></div>',
            unsafe_allow_html=True,
        )

    token_display = f"{result['tokens']:,}" if result.get("tokens") else "N/A"
    st.markdown(
        f"""
        <div class="meta-grid">
            <div class="meta-card">
                <div class="meta-label">Model Used</div>
                <div class="meta-value">{html.escape(result["model_label"])}</div>
            </div>
            <div class="meta-card">
                <div class="meta-label">Time Taken</div>
                <div class="meta-value">{result["elapsed_seconds"]}s</div>
            </div>
            <div class="meta-card">
                <div class="meta-label">Word Count</div>
                <div class="meta-value">{result["word_count"]:,}</div>
            </div>
            <div class="meta-card">
                <div class="meta-label">Total Tokens</div>
                <div class="meta-value">{token_display}</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_report, tab_raw = st.tabs(["📖 Formatted Report", "📋 Raw Markdown"])

    with tab_report:
        with st.container(border=True):
            st.markdown(result["report"])

    with tab_raw:
        st.caption("Hover over the top-right corner of the box below to copy the Markdown.")
        st.code(result["report"], language="markdown")

    # Download buttons
    file_base = slugify(result["topic"])
    dl_col1, dl_col2, _ = st.columns([1.2, 1.2, 2.6])
    with dl_col1:
        st.download_button(
            label="⬇️ Download .md",
            data=result["report"],
            file_name=f"{file_base}.md",
            mime="text/markdown",
            use_container_width=True,
        )
    with dl_col2:
        st.download_button(
            label="⬇️ Download .txt",
            data=result["report"],
            file_name=f"{file_base}.txt",
            mime="text/plain",
            use_container_width=True,
        )

    if result.get("timestamp"):
        st.caption(f"Generated on {result['timestamp']} • Topic: {result['topic']}")
else:
    st.markdown(
        """
        <div style="text-align:center; padding: 2.2rem 1rem; color:#64748B;">
            <div style="font-size:2rem; margin-bottom:0.4rem;">🧭</div>
            <div style="font-size:0.98rem; color:#94A3B8; font-weight:500;">
                Ready when you are — click a sample topic above or type your own question.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    '<div class="studio-footer">Built with CrewAI • Streamlit • DDGS • Google Gemini API (with auto-fallback)</div>',
    unsafe_allow_html=True,
)
