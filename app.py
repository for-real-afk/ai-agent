"""
AgriGPT Backend — FastAPI + LangGraph Agricultural Chatbot
- 2 tools: pest simulation, government schemes
- Web UI with API key field + /configure endpoint
- LangSmith observability via @traceable
- Per-request API key with agent caching
"""

import os
import json
import re
from typing import Annotated, TypedDict, List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, Request, Query, BackgroundTasks
from fastapi.responses import PlainTextResponse, HTMLResponse
from pydantic import BaseModel
from dotenv import load_dotenv

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.tools import StructuredTool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import traceable

# ============================================================
# Environment
# ============================================================
load_dotenv()

GOOGLE_API_KEY    = os.getenv("GOOGLE_API_KEY", "")
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY", "")
MAX_MESSAGES      = 20

# ── LangSmith Observability ──────────────────────────────────
if LANGSMITH_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_ENDPOINT"]   = "https://api.smith.langchain.com"
    os.environ["LANGCHAIN_API_KEY"]    = LANGSMITH_API_KEY
    os.environ["LANGCHAIN_PROJECT"]    = os.getenv("LANGSMITH_PROJECT", "agrigpt-backend")
    print(f"LangSmith tracing enabled → project: {os.environ['LANGCHAIN_PROJECT']}")
else:
    print("LangSmith tracing disabled (set LANGSMITH_API_KEY to enable)")

# ============================================================
# Global state
# ============================================================
global_tool_results: List[Dict[str, Any]] = []
in_memory_history:   Dict[str, list]      = {}
_agent_cache:        Dict[str, Any]       = {}
_current_api_key:    str                  = GOOGLE_API_KEY  # mutable via /configure


# ============================================================
# Tool 1 — Pest & Disease Simulation
# ============================================================
PEST_DATABASE: Dict[str, Dict] = {
    "rice": {
        "pests":    ["Stem Borer", "Brown Plant Hopper", "Leaf Folder", "Gall Midge"],
        "diseases": ["Blast", "Sheath Blight", "Bacterial Leaf Blight", "False Smut"],
        "severity": "High during monsoon season (Jun–Sep)",
        "treatment": (
            "Stem Borer: Chlorantraniliprole 0.4% GR @ 10 kg/ha. "
            "Brown Plant Hopper: Pymetrozine 50% WG @ 300 g/ha. "
            "Blast: Tricyclazole 75% WP @ 600 g/ha."
        ),
        "prevention": "Avoid excess nitrogen, maintain 2–5 cm water depth, use resistant varieties (IR-64, Pusa Basmati).",
    },
    "wheat": {
        "pests":    ["Aphids", "Termites", "Army Worm", "Shoot Fly"],
        "diseases": ["Yellow Rust", "Brown Rust", "Loose Smut", "Powdery Mildew"],
        "severity": "Moderate; peaks Nov–Mar",
        "treatment": (
            "Yellow/Brown Rust: Propiconazole 25% EC @ 500 ml/ha. "
            "Aphids: Dimethoate 30% EC @ 1 L/ha. "
            "Termites: Chlorpyrifos 20% EC @ 3 L/ha in soil."
        ),
        "prevention": "Early sowing (Oct 15–Nov 15), certified seeds, crop rotation with legumes.",
    },
    "tomato": {
        "pests":    ["Fruit Borer", "Whitefly", "Thrips", "Leaf Miner"],
        "diseases": ["Early Blight", "Late Blight", "Tomato Mosaic Virus", "Fusarium Wilt"],
        "severity": "High throughout growing season",
        "treatment": (
            "Fruit Borer: Emamectin Benzoate 5% SG @ 220 g/ha. "
            "Early Blight: Mancozeb 75% WP @ 2 kg/ha. "
            "Whitefly: Imidacloprid 17.8% SL @ 150 ml/ha."
        ),
        "prevention": "Remove crop debris, use yellow sticky traps, maintain 60 cm plant spacing.",
    },
    "cotton": {
        "pests":    ["Pink Bollworm", "Bollworm", "Jassids", "Whitefly", "Thrips"],
        "diseases": ["Leaf Curl Virus", "Bacterial Blight", "Root Rot"],
        "severity": "Very high; Aug–Oct critical period",
        "treatment": (
            "Pink Bollworm: Pheromone traps @ 5/acre + Deltamethrin 2.8% EC. "
            "Bollworm: Spinosad 45% SC @ 160 ml/ha or Bt spray. "
            "Bacterial Blight: Streptomycin 90% + Tetracycline 10% SP @ 400 g/ha."
        ),
        "prevention": "Early sowing, destroy crop residues, plant Bt cotton varieties (Bollgard II).",
    },
    "maize": {
        "pests":    ["Fall Army Worm", "Stem Borer", "Aphids", "Shoot Fly"],
        "diseases": ["Northern Leaf Blight", "Common Rust", "Downy Mildew", "Maize Streak Virus"],
        "severity": "High during Kharif season (Jul–Sep)",
        "treatment": (
            "Fall Army Worm: Spinetoram 11.7% SC @ 450 ml/ha (early whorl stage). "
            "Stem Borer: Carbofuran 3G @ 25 kg/ha. "
            "Downy Mildew: Metalaxyl 8% + Mancozeb 64% WP @ 2.5 kg/ha."
        ),
        "prevention": "Use FAW pheromone traps, early detection, certified hybrid seeds.",
    },
    "soybean": {
        "pests":    ["Girdle Beetle", "Stem Fly", "Whitefly", "Leaf Eating Caterpillar"],
        "diseases": ["Yellow Mosaic", "Pod Blight", "Charcoal Rot", "Bacterial Pustule"],
        "severity": "Moderate to high during Kharif (Jul–Oct)",
        "treatment": (
            "Girdle Beetle: Thiamethoxam 25% WG @ 100 g/ha. "
            "Yellow Mosaic: Control whitefly vector with Imidacloprid 17.8% SL @ 150 ml/ha. "
            "Pod Blight: Carbendazim 50% WP @ 1 kg/ha."
        ),
        "prevention": "Seed treatment with Thiram + Carbendazim, balanced NPK, avoid waterlogging.",
    },
    "potato": {
        "pests":    ["Aphids", "Cutworm", "Potato Tuber Moth", "White Grub"],
        "diseases": ["Late Blight", "Early Blight", "Black Scurf", "Common Scab"],
        "severity": "Very high for Late Blight in cool humid conditions",
        "treatment": (
            "Late Blight: Cymoxanil 8% + Mancozeb 64% WP @ 2.5 kg/ha. "
            "Aphids: Thiamethoxam 25% WG @ 100 g/ha. "
            "Tuber Moth: Spinosad 45% SC @ 160 ml/ha."
        ),
        "prevention": "Use certified seed tubers, avoid overhead irrigation, hilling at 3–4 weeks.",
    },
    "onion": {
        "pests":    ["Thrips", "Onion Fly", "Stem and Bulb Nematode"],
        "diseases": ["Purple Blotch", "Downy Mildew", "Stemphylium Blight", "Basal Rot"],
        "severity": "Moderate; Thrips very common in dry seasons",
        "treatment": (
            "Thrips: Fipronil 5% SC @ 1 L/ha or Spinosad 45% SC @ 160 ml/ha. "
            "Purple Blotch: Mancozeb 75% WP @ 2 kg/ha. "
            "Downy Mildew: Fosetyl-Al 80% WP @ 2.5 kg/ha."
        ),
        "prevention": "Crop rotation (avoid alliums), balanced nitrogen, 15 cm plant spacing.",
    },
}


def simulate_pests(crop_name: str, location: str = "India") -> dict:
    """
    Provides detailed pest and disease simulation for a given crop.
    Returns identified pests, diseases, severity, chemical treatments, and prevention tips.
    Supports: rice, wheat, tomato, cotton, maize, soybean, potato, onion.
    """
    crop_key = crop_name.lower().strip()
    if crop_key in PEST_DATABASE:
        data = PEST_DATABASE[crop_key]
        return {
            "status":     "found",
            "crop":       crop_name,
            "location":   location,
            "pests":      data["pests"],
            "diseases":   data["diseases"],
            "severity":   data["severity"],
            "treatment":  data["treatment"],
            "prevention": data["prevention"],
            "advisory":   f"Inspect {crop_name} fields twice a week during the high-risk period.",
        }
    supported = ", ".join(PEST_DATABASE.keys())
    return {
        "status":    "not_found",
        "crop":      crop_name,
        "location":  location,
        "advisory":  (
            f"No specific pest data for '{crop_name}'. "
            f"Supported crops: {supported}. "
            "General advice: Inspect plants weekly, remove infected parts, consult your local KVK (Krishi Vigyan Kendra)."
        ),
    }


# ============================================================
# Tool 2 — Government Schemes
# ============================================================
SCHEMES_DATABASE: List[Dict] = [
    {
        "name":        "PM-KISAN",
        "full_name":   "Pradhan Mantri Kisan Samman Nidhi",
        "benefit":     "₹6,000/year (3 installments of ₹2,000) direct income support",
        "eligibility": "Small and marginal farmers with cultivable landholding",
        "category":    "income_support",
        "apply_at":    "pmkisan.gov.in or nearest CSC center",
        "documents":   "Aadhaar, land records, bank account",
    },
    {
        "name":        "PM Fasal Bima Yojana",
        "full_name":   "Pradhan Mantri Fasal Bima Yojana",
        "benefit":     "Crop insurance at 1.5–5% premium for food crops and oilseeds",
        "eligibility": "All farmers; compulsory for crop-loan holders",
        "category":    "insurance",
        "apply_at":    "pmfby.gov.in or bank branch",
        "documents":   "Aadhaar, land records, bank account, sowing certificate",
    },
    {
        "name":        "Soil Health Card Scheme",
        "full_name":   "Soil Health Card Scheme",
        "benefit":     "Free soil testing + nutrient recommendation card every 2 years",
        "eligibility": "All farmers",
        "category":    "advisory",
        "apply_at":    "soilhealth.dac.gov.in or local agriculture office",
        "documents":   "Farmer ID or Aadhaar",
    },
    {
        "name":        "Kisan Credit Card (KCC)",
        "full_name":   "Kisan Credit Card Scheme",
        "benefit":     "Revolving credit up to ₹3 lakh at 4% interest (with subvention)",
        "eligibility": "Farmers, sharecroppers, tenant farmers, SHG members",
        "category":    "credit",
        "apply_at":    "Any nationalized bank, cooperative bank, or RRB",
        "documents":   "Aadhaar, land records or tenancy proof",
    },
    {
        "name":        "PM Kisan Maandhan Yojana",
        "full_name":   "PM Kisan Maandhan Yojana",
        "benefit":     "₹3,000/month pension after age 60",
        "eligibility": "Small and marginal farmers aged 18–40",
        "category":    "pension",
        "apply_at":    "maandhan.in or nearest CSC center",
        "documents":   "Aadhaar, bank account, land records",
    },
    {
        "name":        "eNAM",
        "full_name":   "National Agriculture Market",
        "benefit":     "Online trading platform for better price discovery across 1,000+ APMCs",
        "eligibility": "Farmers registered at local APMC",
        "category":    "market_access",
        "apply_at":    "enam.gov.in or local APMC",
        "documents":   "APMC registration, Aadhaar",
    },
    {
        "name":        "RKVY",
        "full_name":   "Rashtriya Krishi Vikas Yojana",
        "benefit":     "State-specific agriculture development grants and subsidies",
        "eligibility": "Varies by state scheme",
        "category":    "development",
        "apply_at":    "State agriculture department",
        "documents":   "Varies by scheme",
    },
    {
        "name":        "PKVY",
        "full_name":   "Paramparagat Krishi Vikas Yojana — Organic Farming",
        "benefit":     "₹50,000/hectare over 3 years for organic farming clusters",
        "eligibility": "Farmer groups (min 50 farmers, 50-acre cluster)",
        "category":    "organic",
        "apply_at":    "State agriculture department",
        "documents":   "Group registration, land records",
    },
    {
        "name":        "MIDH",
        "full_name":   "Mission for Integrated Development of Horticulture",
        "benefit":     "50–100% subsidy on horticulture inputs, cold storage, and poly-houses",
        "eligibility": "Fruit, vegetable, and flower farmers",
        "category":    "horticulture",
        "apply_at":    "State horticulture department",
        "documents":   "Land records, project proposal",
    },
    {
        "name":        "Sub-Mission on Agricultural Mechanization (SMAM)",
        "full_name":   "Sub-Mission on Agricultural Mechanization",
        "benefit":     "40–50% subsidy on farm machinery and equipment",
        "eligibility": "All farmers; priority to small/marginal/SC/ST farmers",
        "category":    "mechanization",
        "apply_at":    "State agriculture department / agrimachinery.nic.in",
        "documents":   "Aadhaar, land records, bank account",
    },
]

VALID_CATEGORIES = {
    "income_support", "insurance", "advisory", "credit", "pension",
    "market_access", "development", "organic", "horticulture", "mechanization", "all",
}


def get_government_schemes(state: str = "All India", category: str = "all") -> dict:
    """
    Returns Indian government agricultural schemes with benefits, eligibility, and how to apply.
    Filter by category: income_support, insurance, credit, pension, market_access, advisory,
    organic, development, horticulture, mechanization, or 'all' for everything.
    """
    cat = category.lower().strip()
    if cat not in VALID_CATEGORIES:
        cat = "all"

    filtered = SCHEMES_DATABASE if cat == "all" else [s for s in SCHEMES_DATABASE if s["category"] == cat]

    schemes_out = [
        {
            "name":        s["name"],
            "benefit":     s["benefit"],
            "eligibility": s["eligibility"],
            "apply_at":    s["apply_at"],
            "documents":   s["documents"],
        }
        for s in filtered
    ]

    return {
        "state":       state,
        "category":    category,
        "total_found": len(schemes_out),
        "schemes":     schemes_out,
        "tip":         "Visit the scheme portal or nearest CSC / Krishi Vigyan Kendra for application assistance.",
    }


pest_simulation_tool = StructuredTool.from_function(
    func=simulate_pests,
    name="simulate_pests",
    description=(
        "Get detailed pest and disease information for a specific crop. "
        "Returns pests, diseases, severity, chemical treatments, and prevention tips. "
        "Use this for ANY question about crop health, pests, diseases, or field problems."
    ),
)

government_schemes_tool = StructuredTool.from_function(
    func=get_government_schemes,
    name="government_schemes",
    description=(
        "Get Indian government agricultural schemes, subsidies, and programs. "
        "Filter by category: income_support, insurance, credit, pension, market_access, "
        "advisory, organic, development, horticulture, mechanization. "
        "Use this for questions about subsidies, loans, insurance, pensions, or government support."
    ),
)

ALL_TOOLS = [pest_simulation_tool, government_schemes_tool]


# ============================================================
# LangGraph State
# ============================================================
class State(TypedDict):
    messages: Annotated[list, add_messages]


# ============================================================
# Agent Builder
# ============================================================
def build_agent(api_key: Optional[str] = None):
    effective_key = api_key or _current_api_key or GOOGLE_API_KEY

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=effective_key,
    )
    llm_with_tools = llm.bind_tools(ALL_TOOLS, tool_choice="auto")

    def agent_node(state: State):
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    def should_continue(state: State):
        last = state["messages"][-1]
        return "tools" if (hasattr(last, "tool_calls") and last.tool_calls) else END

    def tool_execution_node(state: State):
        global global_tool_results
        last_message = state["messages"][-1]
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return {"messages": []}

        out = []
        for tool_call in last_message.tool_calls:
            name      = tool_call["name"]
            args      = tool_call.get("args", {})
            call_id   = tool_call.get("id", "")
            try:
                tool_fn = next((t for t in ALL_TOOLS if t.name == name), None)
                if tool_fn:
                    result = tool_fn.invoke(args)
                    global_tool_results.append({"tool": name, "result": result, "full_result": result})
                    content = json.dumps(result) if isinstance(result, (dict, list)) else str(result)
                    out.append(ToolMessage(content=content, tool_call_id=call_id, name=name))
            except Exception as exc:
                err = {"status": "error", "message": str(exc)}
                global_tool_results.append({"tool": name, "result": err, "full_result": err})
                out.append(ToolMessage(content=str(err), tool_call_id=call_id, name=name))
        return {"messages": out}

    wf = StateGraph(State)
    wf.add_node("agent", agent_node)
    wf.add_node("tools", tool_execution_node)
    wf.add_edge(START, "agent")
    wf.add_conditional_edges("agent", should_continue)
    wf.add_edge("tools", "agent")
    return wf.compile()


def get_agent(api_key: Optional[str] = None):
    """Return cached agent for this key; build on first use."""
    cache_key = (api_key or "default").strip()
    if cache_key not in _agent_cache:
        _agent_cache[cache_key] = build_agent(api_key)
    return _agent_cache[cache_key]


# ── Build default agent at startup ────────────────────────────
print("Building default agent...")
_agent_cache["default"] = build_agent()
print("Agent ready.\n")


# ============================================================
# Memory Helpers (LangSmith traced)
# ============================================================
@traceable(name="load_history")
def load_history(chat_id: str) -> list:
    return in_memory_history.get(chat_id, [])


@traceable(name="save_history")
def save_history(chat_id: str, messages: list, phone_number: Optional[str] = None):
    in_memory_history[chat_id] = messages


# ============================================================
# Utility Functions (LangSmith traced)
# ============================================================
@traceable(name="has_meaningful_tool_results")
def has_meaningful_tool_results(tool_results: List[Dict[str, Any]]) -> bool:
    for tr in tool_results:
        if not isinstance(tr, dict):
            continue
        data = tr.get("full_result") or tr.get("result")
        if isinstance(data, str) and len(data.strip()) > 10:
            return True
        if isinstance(data, dict):
            if data.get("status") == "error":
                continue
            # Our structured tool results always have these keys when successful
            if data.get("schemes") or data.get("pests") or data.get("treatment") or data.get("advisory"):
                return True
            if isinstance(data.get("results"), list) and data["results"]:
                return True
        if isinstance(data, list) and data:
            return True
    return False


@traceable(name="extract_sources")
def extract_sources_from_tool_results(tool_results: List[Dict[str, Any]]) -> List[str]:
    sources = []
    for tr in tool_results:
        if not isinstance(tr, dict):
            continue
        name = tr.get("tool", "unknown")
        data = tr.get("full_result") or tr.get("result")
        if not data:
            continue
        if isinstance(data, dict) and data.get("status") == "error":
            continue
        label = "Pest & Disease Database" if name == "simulate_pests" else "Government Schemes Database"
        if label not in sources:
            sources.append(label)
    return sources


def clean_response_text(text: str) -> str:
    if not text:
        return ""
    cleaned = re.sub(r"```[\s\S]*?```", "", text)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"^#{1,6}\s+", "", cleaned, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*([^*]+)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"\*([^*]+)\*", r"\1", cleaned)
    for marker in ["📚 Sources:", "Sources:"]:
        if marker in cleaned:
            cleaned = cleaned.split(marker)[0]
    return cleaned.strip()


def extract_final_answer(result: dict) -> str:
    for msg in reversed(result["messages"]):
        if isinstance(msg, AIMessage):
            if isinstance(msg.content, str) and msg.content.strip():
                return msg.content
            if isinstance(msg.content, list) and msg.content:
                block = msg.content[0]
                if isinstance(block, dict) and block.get("text", "").strip():
                    return block["text"]
    return "No response generated."


@traceable(name="gemini_fallback")
def get_gemini_fallback(query: str, api_key: Optional[str] = None) -> tuple:
    effective_key = api_key or _current_api_key or GOOGLE_API_KEY
    try:
        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0.7,
            google_api_key=effective_key,
        )
        response = llm.invoke([
            SystemMessage(content="You are an expert agricultural assistant for Indian farmers. Be concise and practical."),
            HumanMessage(content=query),
        ])
        answer = response.content if hasattr(response, "content") else str(response)
        return answer, "success"
    except Exception as exc:
        return f"Unable to generate answer: {exc}", "error"


# ============================================================
# HTML Web UI
# ============================================================
HTML_UI = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>AgriGPT — Agricultural Assistant</title>
<style>
* { box-sizing: border-box; margin: 0; padding: 0; }
body { font-family: 'Segoe UI', sans-serif; background: #f0f4f0; color: #1a1a1a; height: 100vh; display: flex; flex-direction: column; overflow: hidden; }

header { background: #2d6a2d; color: white; padding: 14px 20px; display: flex; align-items: center; gap: 12px; flex-shrink: 0; }
header h1 { font-size: 1.3rem; font-weight: 700; }
header p { font-size: 0.8rem; opacity: 0.75; }

.api-bar { background: #1b4d1b; padding: 10px 20px; display: flex; align-items: center; gap: 10px; flex-wrap: wrap; flex-shrink: 0; }
.api-bar label { color: #c8e6c9; font-size: 0.83rem; white-space: nowrap; }
.api-bar input { flex: 1; min-width: 220px; padding: 7px 12px; border-radius: 6px; border: 1px solid #4caf50; background: #0f2e0f; color: #c8e6c9; font-size: 0.88rem; outline: none; }
.api-bar input:focus { border-color: #81c784; }
.api-bar button { padding: 7px 18px; background: #4caf50; color: white; border: none; border-radius: 6px; cursor: pointer; font-size: 0.83rem; font-weight: 600; }
.api-bar button:hover { background: #388e3c; }
.key-status { font-size: 0.78rem; color: #a5d6a7; }

.main { display: flex; flex: 1; overflow: hidden; }

.sidebar { width: 210px; background: #e8f5e9; border-right: 1px solid #c8e6c9; padding: 14px; display: flex; flex-direction: column; gap: 10px; overflow-y: auto; flex-shrink: 0; }
.sidebar h3 { font-size: 0.78rem; color: #2d6a2d; font-weight: 700; text-transform: uppercase; letter-spacing: 0.5px; }
.tool-card { background: white; border: 1px solid #c8e6c9; border-radius: 8px; padding: 10px; }
.tool-card h4 { font-size: 0.8rem; color: #2d6a2d; font-weight: 700; margin-bottom: 3px; }
.tool-card p { font-size: 0.74rem; color: #555; line-height: 1.4; }
.quick-btn { width: 100%; text-align: left; padding: 7px 10px; background: #f1f8e9; border: 1px solid #aed581; border-radius: 6px; cursor: pointer; font-size: 0.76rem; color: #33691e; transition: background 0.15s; }
.quick-btn:hover { background: #dcedc8; }

.chat-area { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
#messages { flex: 1; overflow-y: auto; padding: 16px; display: flex; flex-direction: column; gap: 12px; }

.msg { max-width: 78%; padding: 10px 14px; border-radius: 14px; font-size: 0.88rem; line-height: 1.55; word-break: break-word; }
.msg.user { align-self: flex-end; background: #2d6a2d; color: white; border-bottom-right-radius: 3px; }
.msg.bot  { align-self: flex-start; background: white; border: 1px solid #ddd; border-bottom-left-radius: 3px; }
.msg.thinking { color: #aaa; font-style: italic; background: #fafafa; border: 1px dashed #ddd; align-self: flex-start; }
.sources { margin-top: 8px; padding-top: 6px; border-top: 1px solid #eee; font-size: 0.74rem; color: #777; }
.sources span { display: inline-block; background: #e8f5e9; color: #2d6a2d; padding: 2px 8px; border-radius: 10px; margin: 2px 3px 0 0; font-weight: 600; }

.input-row { padding: 12px 16px; background: white; border-top: 1px solid #e0e0e0; display: flex; gap: 10px; flex-shrink: 0; }
.input-row input { flex: 1; padding: 10px 14px; border: 1px solid #c8e6c9; border-radius: 8px; font-size: 0.9rem; outline: none; }
.input-row input:focus { border-color: #4caf50; }
.input-row button { padding: 10px 22px; background: #2d6a2d; color: white; border: none; border-radius: 8px; cursor: pointer; font-size: 0.88rem; font-weight: 600; }
.input-row button:hover { background: #1b4d1b; }
.input-row button:disabled { background: #aaa; cursor: not-allowed; }
</style>
</head>
<body>
<header>
  <div style="font-size:1.8rem">🌾</div>
  <div>
    <h1>AgriGPT</h1>
    <p>AI-powered Agricultural Assistant for Indian Farmers</p>
  </div>
</header>

<div class="api-bar">
  <label for="apiKeyInput">Google Gemini API Key:</label>
  <input type="password" id="apiKeyInput" placeholder="AIzaSy..." autocomplete="off" />
  <button onclick="saveApiKey()">Save Key</button>
  <span class="key-status" id="keyStatus"></span>
</div>

<div class="main">
  <div class="sidebar">
    <h3>Available Tools</h3>
    <div class="tool-card">
      <h4>🐛 Pest Simulator</h4>
      <p>Identifies pests and diseases for any crop with treatment and prevention tips.</p>
    </div>
    <div class="tool-card">
      <h4>🏛 Govt Schemes</h4>
      <p>Fetches current subsidies, insurance, credit, pension, and market schemes.</p>
    </div>

    <h3>Quick Prompts</h3>
    <button class="quick-btn" onclick="q('What pests affect rice?')">🌾 Rice pests</button>
    <button class="quick-btn" onclick="q('Pest control for wheat rust')">🌿 Wheat rust</button>
    <button class="quick-btn" onclick="q('Tomato blight treatment')">🍅 Tomato blight</button>
    <button class="quick-btn" onclick="q('Cotton bollworm control')">🌱 Cotton bollworm</button>
    <button class="quick-btn" onclick="q('Maize fall army worm solution')">🌽 Maize FAW</button>
    <button class="quick-btn" onclick="q('Tell me about PM-KISAN scheme')">💰 PM-KISAN</button>
    <button class="quick-btn" onclick="q('Crop insurance schemes for farmers')">🛡 Crop insurance</button>
    <button class="quick-btn" onclick="q('Government schemes for organic farming')">🌿 Organic schemes</button>
    <button class="quick-btn" onclick="q('Farm machinery subsidy schemes')">🚜 Machinery subsidy</button>
  </div>

  <div class="chat-area">
    <div id="messages">
      <div class="msg bot">
        Welcome to <strong>AgriGPT</strong>! I can help you with:<br><br>
        🐛 Crop pest and disease identification + treatment<br>
        🏛 Government agricultural schemes and subsidies<br><br>
        <strong>To start:</strong> Enter your Google Gemini API key above, then ask your question below.
      </div>
    </div>
    <div class="input-row">
      <input type="text" id="msgInput" placeholder="Ask about pests, diseases, or government schemes..." onkeydown="if(event.key==='Enter')sendMessage()" />
      <button id="sendBtn" onclick="sendMessage()">Send</button>
    </div>
  </div>
</div>

<script>
const CHAT_ID = 'web-' + Math.random().toString(36).slice(2, 10);

window.onload = () => {
  const saved = localStorage.getItem('agrigpt_key');
  if (saved) {
    document.getElementById('apiKeyInput').value = saved;
    document.getElementById('keyStatus').textContent = '✓ Key loaded';
  }
};

function saveApiKey() {
  const key = document.getElementById('apiKeyInput').value.trim();
  if (!key) { alert('Please enter your API key.'); return; }
  localStorage.setItem('agrigpt_key', key);
  document.getElementById('keyStatus').textContent = '✓ Key saved';
}

function getKey() { return localStorage.getItem('agrigpt_key') || ''; }

function addMsg(text, role, sources) {
  const wrap = document.getElementById('messages');
  const div  = document.createElement('div');
  div.className = 'msg ' + role;
  div.textContent = text;
  if (sources && sources.length) {
    const s = document.createElement('div');
    s.className = 'sources';
    s.innerHTML = 'Source: ' + sources.map(x => `<span>${x}</span>`).join('');
    div.appendChild(s);
  }
  wrap.appendChild(div);
  wrap.scrollTop = wrap.scrollHeight;
  return div;
}

function q(msg) { document.getElementById('msgInput').value = msg; sendMessage(); }

async function sendMessage() {
  const input   = document.getElementById('msgInput');
  const sendBtn = document.getElementById('sendBtn');
  const message = input.value.trim();
  if (!message) return;

  const key = getKey();
  if (!key) {
    alert('Please enter and save your Google Gemini API key first.');
    document.getElementById('apiKeyInput').focus();
    return;
  }

  addMsg(message, 'user');
  input.value   = '';
  sendBtn.disabled = true;
  const thinking = addMsg('Thinking...', 'thinking');

  try {
    const res  = await fetch('/test/chat', {
      method:  'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ chatId: CHAT_ID, phone_number: 'web-user', message, google_api_key: key }),
    });
    const data = await res.json();
    thinking.remove();
    res.ok
      ? addMsg(data.response, 'bot', data.sources)
      : addMsg('Error: ' + (data.detail || 'Request failed'), 'bot');
  } catch (e) {
    thinking.remove();
    addMsg('Network error: ' + e.message, 'bot');
  } finally {
    sendBtn.disabled = false;
    input.focus();
  }
}
</script>
</body>
</html>"""


# ============================================================
# FastAPI App
# ============================================================
app = FastAPI(title="AgriGPT API", version="2.0.0", description="Agricultural AI Agent Backend")


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def web_ui():
    return HTML_UI


@app.get("/hi", tags=["Health"])
async def hi():
    return {"message": "Hi Claude !!", "status": "ok", "version": "2.0.0"}


# ── Webhook (WhatsApp) ────────────────────────────────────────
@app.get("/webhook", tags=["Webhook"])
async def verify_webhook(
    hub_mode:         Optional[str] = Query(None, alias="hub.mode"),
    hub_verify_token: Optional[str] = Query(None, alias="hub.verify_token"),
    hub_challenge:    Optional[str] = Query(None, alias="hub.challenge"),
):
    token = os.getenv("WHATSAPP_VERIFY_TOKEN", "test_verify_token_123")
    if hub_mode == "subscribe" and hub_verify_token == token:
        return PlainTextResponse(content=hub_challenge, status_code=200)
    raise HTTPException(status_code=403, detail="Webhook verification failed.")


@app.post("/webhook", tags=["Webhook"])
async def receive_webhook(request: Request, background_tasks: BackgroundTasks):
    payload = await request.json()
    try:
        entry    = payload.get("entry", [{}])[0]
        changes  = entry.get("changes", [{}])[0]
        value    = changes.get("value", {})
        messages = value.get("messages", [])
        if not messages:
            return {"status": "ok"}
        message = messages[0]
        if message.get("type") != "text":
            return {"status": "ok"}
        phone_number = message.get("from")
        user_message = message["text"].get("body", "").strip()
        if not phone_number or not user_message:
            return {"status": "ok"}
        print(f"[Webhook] {phone_number}: {user_message}")
    except Exception as exc:
        print(f"[Webhook] Parse error: {exc}")
    return {"status": "ok"}


# ── Configure endpoint — set global API key ──────────────────
class ConfigureRequest(BaseModel):
    google_api_key: str

class ConfigureResponse(BaseModel):
    status:  str
    message: str

@app.post("/configure", response_model=ConfigureResponse, tags=["Configuration"])
def configure(req: ConfigureRequest):
    """Set the global Google Gemini API key and rebuild the default agent."""
    global _current_api_key
    key = req.google_api_key.strip()
    if not key:
        raise HTTPException(status_code=400, detail="API key cannot be empty.")
    _current_api_key = key
    # Rebuild default agent with new key; clear cache so next request uses new key
    _agent_cache.clear()
    _agent_cache["default"] = build_agent(key)
    return ConfigureResponse(status="ok", message="API key updated and agent rebuilt.")


# ── Chat models ──────────────────────────────────────────────
class ChatRequest(BaseModel):
    chatId:         str
    phone_number:   str
    message:        str
    google_api_key: Optional[str] = None  # per-request key overrides global

class ChatResponse(BaseModel):
    chatId:       str
    phone_number: str
    response:     str
    sources:      List[str] = []


# ── Main chat endpoint ───────────────────────────────────────
@app.post("/test/chat", response_model=ChatResponse, tags=["Chat"])
def test_chat(request: ChatRequest):
    """
    Chat with the AgriGPT agent. Pass google_api_key per-request or set it
    globally via POST /configure. Includes LangSmith tracing when enabled.
    """
    global global_tool_results
    global_tool_results.clear()

    try:
        agent   = get_agent(request.google_api_key)
        history = load_history(request.chatId)
        history = [m for m in history if not isinstance(m, SystemMessage)]

        system_prompt = SystemMessage(content="""You are AgriGPT, an expert agricultural assistant for Indian farmers.

TOOL USAGE — mandatory:
1. Use 'simulate_pests' for ANY question about crop pests, diseases, field problems, or crop health.
2. Use 'government_schemes' for ANY question about subsidies, loans, insurance, pensions, or government support.
3. Always call a tool before answering — never rely on memory alone.

RESPONSE FORMAT:
- Plain text only, no markdown symbols or bullet asterisks
- Be concise, practical, and farmer-friendly
- Include specific product names and dosages when available""")

        messages = [system_prompt] + history + [HumanMessage(content=request.message)]
        result   = agent.invoke({"messages": messages})

        final_answer = extract_final_answer(result)
        save_history(request.chatId, result["messages"], phone_number=request.phone_number)

        if has_meaningful_tool_results(global_tool_results):
            sources = extract_sources_from_tool_results(global_tool_results) or ["AgriGPT Knowledge Base"]
        else:
            fallback, status = get_gemini_fallback(request.message, request.google_api_key)
            final_answer     = fallback if status == "success" else final_answer
            sources          = ["Gemini AI"] if status == "success" else []

        return ChatResponse(
            chatId=request.chatId,
            phone_number=request.phone_number,
            response=clean_response_text(final_answer),
            sources=sources,
        )

    except Exception as exc:
        import traceback; traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/chat", response_model=ChatResponse, tags=["Chat"])
def chat(request: ChatRequest):
    """Production alias for /test/chat."""
    return test_chat(request)


# ============================================================
# Entry Point
# ============================================================
if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8030))
    uvicorn.run(app, host="0.0.0.0", port=port)
