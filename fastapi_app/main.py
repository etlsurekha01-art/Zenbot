from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pathlib import Path
import os
from dotenv import load_dotenv
import re
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage

# Load environment variables from a .env file if present (default lookup)
load_dotenv()

# Set DATA_FILE to repository root (one level above fastapi_app)
BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "zenith_product.txt"

app = FastAPI(title="ZenithSteel Assistant API")
templates = Jinja2Templates(directory=str(Path(__file__).resolve().parents[0] / "templates"))

def load_internal_record() -> str:
    if not DATA_FILE.exists():
        return ""
    return DATA_FILE.read_text(encoding="utf-8")


def parse_record(text: str):
    parsed = {
        "fe550d_strengths": {},
        "fe500_strength": None,
        "prices": {},
        "delivery": {},
        "discounts": {},
    }

    # Fe550D strengths (lines like '- 8mm: 565 N/mm²')
    fe550_block = re.search(r"Product:\s*TMT Bar Fe 550D(.*?)(?:Product:|ZenithSteel Official Pricing|$)", text, re.S)
    if fe550_block:
        for m in re.finditer(r"-\s*(\d+mm):\s*([0-9]+)\s*N/mm²", fe550_block.group(1)):
            parsed["fe550d_strengths"][m.group(1)] = f"{m.group(2)} N/mm²"

    # Fe500 strength
    fe500 = re.search(r"Product:\s*TMT Bar Fe 500\s*\n\s*Yield Strength:\s*([0-9]+)\s*N/mm²", text)
    if fe500:
        parsed["fe500_strength"] = f"{fe500.group(1)} N/mm²"

    # Prices block
    prices_block = re.search(r"TMT Bar Prices \(per MT\):(.*?)(?:\n\n|Note:|$)", text, re.S)
    if prices_block:
        for m in re.finditer(r"-\s*(\d+mm):\s*₹([0-9,]+)\s*per MT", prices_block.group(1)):
            amount = "₹" + m.group(2).replace(",", "")
            # keep comma formatting consistent with source (but store normalized)
            parsed["prices"][m.group(1)] = f"{amount} per MT"

    # Delivery
    # Capture the entire Delivery Timelines section up to Discount Policy (don't stop at the first blank line)
    delivery_block = re.search(r"Delivery Timelines:(.*?)(?:Discount Policy:|$)", text, re.S)
    if delivery_block:
        for m in re.finditer(r"-?\s*([A-Za-z ]+):\s*([0-9\-]+\s*business days)", delivery_block.group(1)):
            city = m.group(1).strip()
            parsed["delivery"][city.lower()] = m.group(2).strip()
        # also handle lines without leading dash
        for m in re.finditer(r"^([A-Za-z ]+):\s*([0-9\-]+\s*business days)$", delivery_block.group(1), re.M):
            city = m.group(1).strip()
            parsed["delivery"][city.lower()] = m.group(2).strip()

    # Discounts
    discounts_block = re.search(r"Discount Policy:(.*)$", text, re.S)
    if discounts_block:
        for m in re.finditer(r"Orders above ([0-9]+) MT:\s*([0-9.]+)% discount", discounts_block.group(1)):
            parsed["discounts"][int(m.group(1))] = f"{m.group(2)}% discount"

    return parsed


INTERNAL_TEXT = load_internal_record()
PARSED = parse_record(INTERNAL_TEXT)

# Load .env from the application directory (fastapi_app/.env). Do not print the key.
APP_DIR = Path(__file__).resolve().parents[0]
dotenv_path = APP_DIR / ".env"
load_dotenv(dotenv_path=str(dotenv_path))
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize LangChain Gemini LLM using ChatGoogleGenerativeAI
# Use Gemini model: gemini-2.5-flash-lite and GEMINI_API_KEY from environment
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", google_api_key=GEMINI_API_KEY)

# Optional: initialize LangSmith client for tracing/logging runs when configured.
# This is non-fatal: if LangSmith isn't available or not configured, we continue without tracing.
LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
LANGSMITH_ENDPOINT = os.getenv("LANGSMITH_ENDPOINT")
langsmith_client = None
if LANGSMITH_API_KEY:
    try:
        # Import here to avoid hard dependency at module import time if not installed
        from langsmith.client import Client as LangSmithClient

        # Try to enable OTEL tracer provider (recommended) if helper is available
        try:
            from langsmith._internal.otel._otel_client import get_otlp_tracer_provider

            tracer = get_otlp_tracer_provider()
        except Exception:
            tracer = None

        # Create client with api_url and api_key; pass tracer if available
        client_kwargs = {}
        if LANGSMITH_ENDPOINT:
            client_kwargs["api_url"] = LANGSMITH_ENDPOINT
        client_kwargs["api_key"] = LANGSMITH_API_KEY
        if tracer is not None:
            client_kwargs["otel_tracer_provider"] = tracer
            client_kwargs["otel_enabled"] = True

        langsmith_client = LangSmithClient(**client_kwargs)
    except Exception:
        # If LangSmith can't be initialized, leave client as None (fail-safe)
        langsmith_client = None


def _record_langsmith_run(name: str, query: str, response_text: str = None, error: Exception = None):
    """Record a lightweight run in LangSmith if the client is configured.

    This helper is intentionally conservative: it only records non-secret fields
    (query and response_text) and swallows all errors to avoid impacting the
    main request flow.
    """
    if langsmith_client is None:
        return
    try:
        inputs = {"query": query}
        outputs = {}
        if response_text is not None:
            outputs["response"] = response_text
        if error is not None:
            outputs["error"] = str(error)

        # Include minimal metadata (model) for observability without secrets
        metadata = {"model": "gemini-2.5-flash-lite"}

        # create_run is used here for a simple observability record. If the
        # langsmith client version in the environment expects different args
        # this call is guarded by try/except to remain non-fatal.
        langsmith_client.create_run(
            name=name,
            inputs=inputs,
            outputs=outputs,
            metadata=metadata,
            run_type="llm",
        )
    except Exception:
        # Never raise from telemetry; it's best-effort only.
        return


def answer_query(user_query: str) -> str:
    q = user_query.strip().lower()

    # Price by diameter
    m = re.search(r"(\d+\s*mm)", q)
    if "price" in q or "₹" in q or "per mt" in q or m:
        if m:
            mm = m.group(1).replace(" ", "")
            # Normalize e.g., '8mm'
            if mm in PARSED["prices"]:
                # format numeric rupee with commas to match source style
                # source stored without commas in amount; reconstruct common formatting
                amount = PARSED["prices"][mm]
                # Try to restore comma-formatting from source by mapping known values
                # But avoid guessing: return exactly stored string with rupee symbol
                return f"{mm}: {amount}"
        # if user asked price without diameter, return concise price list
        if "price" in q or "per mt" in q:
            if PARSED["prices"]:
                lines = []
                for k in sorted(PARSED["prices"], key=lambda x: int(x.replace("mm", ""))):
                    lines.append(f"{k}: {PARSED['prices'][k]}")
                return "; ".join(lines)

    # Yield strength queries
    if "yield" in q or "strength" in q or "n/mm²" in q:
        # check for product mention
        if "fe 550" in q or "550" in q:
            m = re.search(r"(\d+\s*mm)", q)
            if m:
                mm = m.group(1).replace(" ", "")
                if mm in PARSED["fe550d_strengths"]:
                    return f"Yield Strength — TMT Bar Fe 550D, {mm}: {PARSED['fe550d_strengths'][mm]}"
            # if no mm specified, return all sizes
            if PARSED["fe550d_strengths"]:
                lines = [f"{k}: {v}" for k, v in PARSED["fe550d_strengths"].items()]
                return "; ".join(lines)
        if "fe 500" in q or "fe500" in q or "fe 500" in user_query:
            if PARSED["fe500_strength"]:
                return f"Yield Strength — TMT Bar Fe 500: {PARSED['fe500_strength']}"

    # Delivery timelines
    for city in PARSED["delivery"]:
        if city in q:
            return f"{city.title()}: {PARSED['delivery'][city]}"
    if "delivery" in q or "timeline" in q:
        # return full delivery list
        if PARSED["delivery"]:
            lines = [f"{c.title()}: {v}" for c, v in PARSED["delivery"].items()]
            return "; ".join(lines)

    # Discounts
    if "discount" in q or "discounts" in q:
        if PARSED["discounts"]:
            lines = [f"Orders above {k} MT: {v}" for k, v in sorted(PARSED["discounts"].items())]
            return "; ".join(lines)

    # Ductility, usage, standard
    if "ductility" in q:
        if "High elongation grade" in INTERNAL_TEXT:
            return "Ductility: High elongation grade"
    if "usage" in q or "used" in q:
        m = re.search(r"Usage:\s*(.*)", INTERNAL_TEXT)
        if m:
            return f"Usage: {m.group(1).strip()}"
    if "standard" in q or "is 1786" in q:
        if "IS 1786:2008" in INTERNAL_TEXT:
            return "Standard: IS 1786:2008"

    # If nothing matches, must return the exact fallback per policy
    return "I don't have verified information in internal records."


@app.get("/", response_class=HTMLResponse)
async def ui(request: Request):
    # Keep the original root UI for backward compatibility.
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/zenbot", response_class=HTMLResponse)
async def zenbot_ui(request: Request):
    """Dedicated ZenithSteel ZenBot UI (clear branding, internal-only)."""
    return templates.TemplateResponse("zenbot.html", {"request": request})


@app.post("/api/query")
async def api_query(query: str = Form(...)):
    # First try to answer from internal records
    answer = answer_query(query)
    # If internal records don't have verified info, fall back to LLM invocation
    if answer == "I don't have verified information in internal records.":
        try:
            # Invoke LangChain Gemini LLM with a HumanMessage and return its content
            resp = llm.invoke([HumanMessage(content=query)])
            # Prefer resp.content if available
            if hasattr(resp, "content") and resp.content:
                answer = resp.content
            elif isinstance(resp, (list, tuple)) and len(resp) > 0:
                first = resp[0]
                if hasattr(first, "content") and first.content:
                    answer = first.content
                elif isinstance(first, dict) and "content" in first:
                    answer = first["content"]
                else:
                    answer = str(first)
            else:
                answer = str(resp)
        except Exception:
            # On any LLM error, keep the original safe fallback message
            answer = "I don't have verified information in internal records."
        else:
            # If we did get an answer from the LLM, record the run in LangSmith (best-effort)
            # using the conservative helper that won't surface secrets or raise.
            try:
                _record_langsmith_run("zenbot.llm.invoke", query, response_text=answer)
            except Exception:
                # _record_langsmith_run already swallows exceptions, but be defensive here.
                pass

    return JSONResponse({"answer": answer})


@app.get("/api/key-status")
async def key_status():
    """Return whether a GEMINI_API_KEY is present in the loaded environment (value not returned)."""
    present = bool(GEMINI_API_KEY)
    # Also include whether LangSmith is configured (presence only, not values)
    langsmith_present = bool(LANGSMITH_API_KEY)
    return JSONResponse({"gemini_api_key_present": present, "langsmith_api_key_present": langsmith_present})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
