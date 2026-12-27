"""
Single-Agent AI Research Engine powered by CrewAI, DDGS, and Google Gemini.
Built for 2026 compatibility with automatic free-tier model fallback.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional

from crewai import LLM, Agent, Crew, Process, Task
from crewai.tools import tool
from ddgs import DDGS
from ddgs.exceptions import DDGSException, RatelimitException, TimeoutException


# Ordered primary -> fallback model chain (all active & free-tier eligible as of Dec 2026)
GEMINI_MODELS: List[Dict[str, str]] = [
    {
        "id": "gemini/gemini-helium",
        "label": "Gemini Helium",
        "tag": "Primary • Fastest & Smartest",
    },
    {
        "id": "gemini/gemini-4-hydrogen",
        "label": "Gemini Hydrogen",
        "tag": "Fallback 1 • High Intelligence",
    },
    {
        "id": "gemini/gemini-3.8-flash",
        "label": "Gemini 3.8 Flash",
        "tag": "Fallback 2 • Balanced Free Tier",
    },
    {
        "id": "gemini/gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash-Lite",
        "tag": "Fallback 3 • Lightweight & High Availability",
    },
]

MODEL_LABEL_MAP: Dict[str, str] = {m["id"]: m["label"] for m in GEMINI_MODELS}

DEPTH_CONFIG: Dict[str, Dict[str, str]] = {
    "Executive Brief": {
        "length": "450–650 words",
        "sections": (
            "Title, Executive Summary (3–4 sentences), 4–6 Key Findings with inline citations, "
            "Quick Takeaways, and Sources list with clickable markdown links."
        ),
        "searches": "2–3 focused searches",
    },
    "Standard Report": {
        "length": "800–1,200 words",
        "sections": (
            "Title, Executive Summary, Background & Context, Detailed Findings (grouped by subheadings), "
            "Comparison Table (only if relevant), Practical Implications / Challenges, "
            "Conclusion, and Sources list with clickable markdown links."
        ),
        "searches": "3–4 focused searches",
    },
    "Deep Dive": {
        "length": "1,400–2,000 words",
        "sections": (
            "Title, Executive Summary, Introduction & Scope, In-Depth Thematic Analysis (4+ subsections), "
            "Data/Key Metrics or Comparison Table, Risks & Limitations, Future Outlook, "
            "Actionable Takeaways, and numbered Sources list with clickable markdown links."
        ),
        "searches": "4–5 focused searches",
    },
}


@tool("Web Research Search")
def web_search(query: str) -> str:
    """Search the live web using free DDGS metasearch and return titles, URLs, and snippets."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return "Search error: Please provide a non-empty search query."

    last_error = ""
    for attempt in range(2):
        try:
            # Small pause reduces rate-limiting on shared cloud IPs like Streamlit Cloud
            time.sleep(0.5 if attempt == 0 else 1.8)
            # backend="auto" lets ddgs spread queries across available search engines
            results = DDGS().text(cleaned_query, max_results=6, backend="auto")

            if not results:
                return f"No web results found for query: {cleaned_query}. Try broader keywords."

            formatted: List[str] = []
            for idx, item in enumerate(results, start=1):
                title = str(item.get("title", "Untitled")).strip()
                url = str(item.get("href", "")).strip()
                snippet = str(item.get("body", "")).strip()
                formatted.append(
                    f"[{idx}] {title}\n"
                    f"URL: {url}\n"
                    f"Summary: {snippet}"
                )
            return "\n\n".join(formatted)

        except RatelimitException:
            last_error = "Search rate limit hit briefly."
        except TimeoutException:
            last_error = "Search request timed out."
        except DDGSException as exc:
            last_error = f"Search failed: {exc}"
        except Exception as exc:
            last_error = f"Unexpected search error: {exc}"

    return (
        f"Web search unavailable right now ({last_error}). "
        "Try one simpler query or note clearly that live search was temporarily limited."
    )


def _classify_error(exc: Exception) -> str:
    """Return 'auth', 'fallback', or 'fatal' so we handle errors smartly."""
    msg = str(exc).lower()

    auth_markers = (
        "api_key_invalid",
        "invalid api key",
        "api key not valid",
        "unauthenticated",
        "permission_denied",
        "401",
    )
    if any(m in msg for m in auth_markers):
        return "auth"

    fallback_markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "ratelimit",
        "quota",
        "too many requests",
        "503",
        "unavailable",
        "overloaded",
        "high demand",
        "504",
        "deadline_exceeded",
        "timed out",
        "timeout",
        "404",
        "not found",
        "deprecated",
    )
    if any(m in msg for m in fallback_markers):
        return "fallback"

    return "fatal"


def _build_model_order(primary_model_id: str, enable_fallback: bool) -> List[str]:
    """Place the chosen primary model first, followed by remaining fallbacks."""
    ordered = [primary_model_id]
    if enable_fallback:
        for model in GEMINI_MODELS:
            if model["id"] != primary_model_id:
                ordered.append(model["id"])
    return ordered


def _extract_token_count(crew: Crew, result: Any) -> Optional[int]:
    """Safely read total tokens without crashing across minor CrewAI updates."""
    for obj in (result, crew):
        metrics = getattr(obj, "token_usage", None) or getattr(obj, "usage_metrics", None)
        if metrics is None:
            continue
        if isinstance(metrics, dict):
            total = metrics.get("total_tokens")
            if isinstance(total, int):
                return total
        else:
            total = getattr(metrics, "total_tokens", None)
            if isinstance(total, int):
                return total
    return None


def run_research(
    topic: str,
    api_key: str,
    primary_model_id: str = "gemini/gemini-helium",
    enable_fallback: bool = True,
    depth: str = "Standard Report",
    audience: str = "Beginner-Friendly",
    status_callback: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """
    Execute a single-agent CrewAI research workflow on `topic`.
    Automatically falls back across active free-tier Gemini models when limits occur.
    """
    clean_topic = topic.strip()
    clean_key = api_key.strip()

    if not clean_topic:
        raise ValueError("Please enter a research topic first.")
    if not clean_key:
        raise ValueError("Please provide a valid Gemini API key.")

    depth_cfg = DEPTH_CONFIG.get(depth, DEPTH_CONFIG["Standard Report"])
    model_chain = _build_model_order(primary_model_id, enable_fallback)
    start_time = time.time()
    errors_seen: List[str] = []

    for index, model_id in enumerate(model_chain):
        label = MODEL_LABEL_MAP.get(model_id, model_id)
        is_fallback = index > 0

        if status_callback:
            if is_fallback:
                status_callback(f"Switching to fallback model: **{label}**...")
            else:
                status_callback(f"Researching with **{label}** and live web search...")

        try:
            # IMPORTANT (2026): Do NOT pass temperature, top_p, thinking_budget,
            # frequency_penalty, or presence_penalty — Gemini Helium ignores sampling
            # args and returns HTTP 400 on deprecated penalty/budget args.
            llm = LLM(
                model=model_id,
                api_key=clean_key,
                timeout=120,
            )

            researcher = Agent(
                role="Lead AI Research Analyst",
                goal=(
                    f"Research '{clean_topic}' accurately using live web search and write a "
                    f"clear, well-structured, source-backed report for a {audience.lower()} reader."
                ),
                backstory=(
                    "You are a meticulous, honest research analyst who verifies facts using "
                    "live search results before writing. You never invent statistics, dates, "
                    "or URLs. Every URL you cite comes strictly from the Web Research Search tool."
                ),
                tools=[web_search],
                llm=llm,
                max_iter=6,  # Prevents runaway loops & protects your free Gemini quota
                allow_delegation=False,
                verbose=False,
            )

            research_task = Task(
                description=(
                    f"Research the topic: **{clean_topic}**\n\n"
                    f"Audience level: {audience}\n"
                    f"Target length: {depth_cfg['length']}\n"
                    f"Search budget: Run {depth_cfg['searches']} using the Web Research Search tool "
                    "(vary keywords to cover latest facts, real examples, and credible sources).\n\n"
                    "Strict accuracy rules:\n"
                    "1. Ground factual claims, numbers, dates, and URLs in search tool output.\n"
                    "2. Never fabricate citations or broken links.\n"
                    "3. If web search returns limited results, be transparent about it.\n"
                    "4. Format cleanly in Markdown with crisp headings, bullet points, and bold key terms.\n\n"
                    f"Required structure:\n{depth_cfg['sections']}"
                ),
                expected_output=(
                    f"A publication-ready Markdown research report ({depth_cfg['length']}) "
                    f"tailored for a {audience.lower()} audience, ending with verified source links."
                ),
                agent=researcher,
            )

            crew = Crew(
                agents=[researcher],
                tasks=[research_task],
                process=Process.sequential,
                verbose=False,
            )

            result = crew.kickoff()
            report_text = getattr(result, "raw", None) or str(result)
            report_text = report_text.strip()

            if not report_text:
                raise RuntimeError("Model returned an empty report.")

            elapsed = round(time.time() - start_time, 1)
            return {
                "topic": clean_topic,
                "report": report_text,
                "model_id": model_id,
                "model_label": label,
                "used_fallback": is_fallback,
                "attempted_errors": errors_seen,
                "elapsed_seconds": elapsed,
                "word_count": len(report_text.split()),
                "tokens": _extract_token_count(crew, result),
            }

        except Exception as exc:
            error_type = _classify_error(exc)
            short_reason = str(exc).replace("\n", " ")[:180]
            errors_seen.append(f"{label}: {short_reason}")

            if error_type == "auth":
                raise RuntimeError(
                    "Your Gemini API key appears invalid or lacks permission. "
                    "Please verify your key in Google AI Studio and try again."
                ) from exc

            if error_type == "fallback" and index < len(model_chain) - 1:
                next_label = MODEL_LABEL_MAP.get(model_chain[index + 1], model_chain[index + 1])
                if status_callback:
                    status_callback(
                        f"**{label}** hit a temporary limit/overload — trying **{next_label}** in 1.5s..."
                    )
                time.sleep(1.5)
                continue

            if error_type == "fatal":
                raise RuntimeError(f"Error while running {label}: {short_reason}") from exc

    raise RuntimeError(
        "All Gemini models in your fallback chain are temporarily busy or rate-limited. "
        "Please wait about 60 seconds and try again.\n\n"
        "Details:\n- " + "\n- ".join(errors_seen)
    )
