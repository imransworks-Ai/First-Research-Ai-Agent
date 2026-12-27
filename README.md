# AI Research Studio (CrewAI + Gemini Helium)

A beginner-friendly **single-agent AI research web app** built with **CrewAI**, **Streamlit**, free **DDGS** web search, and **Google Gemini Helium**—featuring automatic fallback to backup free-tier Gemini models when rate limits occur.

## Features
- Single-agent CrewAI researcher with live web search (`ddgs`)
- Powered by **Gemini Helium** (`gemini-helium`)
- Automatic fallback chain: `Gemini Helium → Gemini Hydrogen → Gemini 3.8 Flash → Gemini 3.5 Flash-Lite`
- Report depth & audience selectors, session history, Markdown copy, and `.md` / `.txt` export

## Local Run
```bash
pip install -r requirements.txt
cp .env.example .env   # Add your GEMINI_API_KEY
streamlit run app.py
```

## Deploy to Streamlit Community Cloud
1. Push this repo to GitHub (never commit `.env` or `.streamlit/secrets.toml`).
2. Visit [share.streamlit.io](https://share.streamlit.io) → **Create app**.
3. Select this repository, branch `main`, and main file `app.py`.
4. Open **Advanced settings** → choose **Python 3.12**.
5. Optional: Paste `GEMINI_API_KEY = "your_key_here"` inside **Secrets** (or leave empty so visitors enter their own key in the sidebar).
