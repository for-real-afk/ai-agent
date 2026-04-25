# AgriGPT Backend

A FastAPI + LangGraph agricultural chatbot powered by Google Gemini 2.5 Flash. Provides crop pest identification, disease management, and government scheme information for Indian farmers via a web UI and REST API.

**Live demo:** _set after Render deploy_

---

## Features

- **Pest & Disease Simulator** — detailed treatment and prevention data for 8 major crops (rice, wheat, tomato, cotton, maize, soybean, potato, onion)
- **Government Schemes** — 10 current schemes (PM-KISAN, KCC, PMFBY, SMAM, MIDH, and more) with eligibility and application details, filterable by category
- **Web UI** — chat interface at `/` with an in-browser API key field; no backend restart needed to change keys
- **Per-request API key** — pass `google_api_key` in the request body or set it globally via `POST /configure`
- **Gemini fallback** — if tools return no results, falls back to a direct Gemini call
- **LangSmith observability** — automatic LangGraph tracing + `@traceable` on key functions when `LANGSMITH_API_KEY` is set
- **WhatsApp webhook** — ready-to-wire Meta Cloud API handler
- **Multi-turn memory** — per `chatId` in-memory history (up to 20 messages)

---

## Tech Stack

| Layer | Technology |
|---|---|
| API framework | FastAPI + Uvicorn |
| LLM | Google Gemini 2.5 Flash (`langchain-google-genai`) |
| Agent orchestration | LangGraph |
| Observability | LangSmith (`@traceable`) |
| HTTP client | httpx |
| Validation | Pydantic v2 |
| Deployment | Render (render.yaml) / Docker |

---

## Project Structure

```
.
├── app.py              # All agent, tool, API, and UI logic
├── render.yaml         # Render deployment blueprint
├── Dockerfile          # Docker alternative
├── .python-version     # Pins Python 3.11 for Render
├── requirements.txt
├── .env.example        # Environment variable template
├── setup-hooks.sh      # Activates pre-push test hook
└── CLAUDE.md           # Claude Code instructions (CI/CD, test rules)
```

---

## Environment Variables

Copy `.env.example` to `.env` and fill in your values:

```env
# Required
GOOGLE_API_KEY=your_gemini_api_key

# LangSmith observability (optional — enables tracing)
LANGSMITH_API_KEY=your_langsmith_api_key
LANGSMITH_PROJECT=agrigpt-backend

# WhatsApp webhook verification (optional)
WHATSAPP_VERIFY_TOKEN=test_verify_token_123
```

> The `GOOGLE_API_KEY` can also be supplied per-request in the request body or via `POST /configure` — no restart needed.

---

## Local Setup

```bash
# 1. Clone
git clone https://github.com/for-real-afk/ai-agent.git
cd ai-agent

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure
cp .env.example .env
# add your GOOGLE_API_KEY to .env

# 4. Run
uvicorn app:app --host 0.0.0.0 --port 8030 --reload
```

Open **`http://localhost:8030`** — the web UI loads with a chat interface and API key field.

---

## Deploy to Render

1. Push this repo to GitHub
2. Go to [render.com](https://render.com) → **New → Blueprint**
3. Connect your GitHub repo — Render auto-detects `render.yaml`
4. Set secret env vars in the Render dashboard:
   - `GOOGLE_API_KEY`
   - `LANGSMITH_API_KEY` _(optional)_
   - `WHATSAPP_VERIFY_TOKEN` _(optional)_
5. Click **Apply** — Render builds and deploys automatically

> Free tier spins down after 15 min of inactivity (first request after sleep ~30s). Upgrade to Starter ($7/mo) for always-on.

---

## API Reference

### `GET /`
Serves the web chat UI. Enter your Gemini API key in the key field and start chatting.

---

### `POST /configure`
Set the global Gemini API key server-side and rebuild the agent.

```json
{ "google_api_key": "AIzaSy..." }
```

Response:
```json
{ "status": "ok", "message": "API key updated and agent rebuilt." }
```

---

### `POST /test/chat`
Main chat endpoint.

**Request:**
```json
{
  "chatId":         "abc-123",
  "phone_number":   "919999999999",
  "message":        "What pests affect rice?",
  "google_api_key": "AIzaSy..."
}
```

**Response:**
```json
{
  "chatId":       "abc-123",
  "phone_number": "919999999999",
  "response":     "Rice is commonly affected by Stem Borer, Brown Plant Hopper...",
  "sources":      ["Pest & Disease Database"]
}
```

> `google_api_key` is optional if set via `.env` or `POST /configure`.

---

### `POST /chat`
Production alias for `/test/chat` — identical behaviour.

---

### `GET /hi`
Health check.

```json
{ "message": "Hi Claude !!", "status": "ok", "version": "2.0.0" }
```

---

### `GET /webhook`
WhatsApp webhook verification (Meta Cloud API handshake).

### `POST /webhook`
Receives WhatsApp message events. Returns `{"status": "ok"}` immediately.

---

### `GET /docs`
Auto-generated Swagger UI with all endpoints and request/response schemas.

---

## Tools

### `simulate_pests(crop_name, location)`
Returns pests, diseases, severity, chemical treatments (with dosages), and prevention tips.

Supported crops: `rice`, `wheat`, `tomato`, `cotton`, `maize`, `soybean`, `potato`, `onion`

### `government_schemes(state, category)`
Returns matching government schemes with benefit, eligibility, application portal, and required documents.

Categories: `income_support`, `insurance`, `credit`, `pension`, `market_access`, `advisory`, `organic`, `development`, `horticulture`, `mechanization`

---

## LangSmith Observability

Set `LANGSMITH_API_KEY` in your environment. The following are traced automatically:

| Traced function | What it captures |
|---|---|
| LangGraph agent runs | Full message flow, tool calls, LLM outputs |
| `load_history` | Chat history retrieval per `chatId` |
| `save_history` | History persistence |
| `has_meaningful_tool_results` | Tool result evaluation logic |
| `extract_sources` | Source attribution logic |
| `gemini_fallback` | Fallback LLM calls |

View traces at [smith.langchain.com](https://smith.langchain.com) under project `agrigpt-backend`.

---

## System Design

Architecture diagram: https://app.eraser.io/workspace/EosqvWmxFExAt23okqUH
