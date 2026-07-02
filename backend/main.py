"""
main.py
-------
FastAPI backend for flowZint Legal AI.

Endpoints:
    POST /ask           — main RAG query endpoint
    GET  /health        — health check
    GET  /collections   — ChromaDB collection stats

Run locally:
    uvicorn main:app --reload --port 8000

Run in Colab with ngrok:
    See colab_serve.py
"""

import os
import traceback
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rag_pipeline import LegalRAGPipeline


# ── Config from environment ───────────────────────────────────

def load_api_keys():
    """
    Load Gemini API keys from environment.
    Supports multiple keys separated by semicolon (;) or comma (,).
    Example: GEMINI_API_KEYS="key1;key2;key3" or GEMINI_API_KEYS="key1,key2,key3"
    """
    more_api_keys = []
    with open("gemini_api_keys.txt", "r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()   # strips \r, \n, and stray whitespace — not just \n
            if line:               # skip blank lines instead of adding "" as a fake key
                more_api_keys.append(line)
    keys_env = os.getenv(
        "GEMINI_API_KEYS",
        ""
    )
    # Split by semicolon first, then comma, filter out empty strings
    if ";" in keys_env:
        keys = [k.strip() for k in keys_env.split(";") if k.strip()]
    else:
        keys = [k.strip() for k in keys_env.split(",") if k.strip()]
    keys = keys + more_api_keys
    return keys

GEMINI_API_KEYS = load_api_keys()
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./embeddings/chroma_db")
EMBED_MODEL    = os.getenv("EMBED_MODEL",    "all-MiniLM-L6-v2")
DEVICE         = os.getenv("DEVICE",         "cpu")   # "cuda" on Colab T4

# Global pipeline instance (loaded once at startup)
pipeline: LegalRAGPipeline = None


# ── Lifespan (startup / shutdown) ─────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    if not GEMINI_API_KEYS:
        raise RuntimeError("GEMINI_API_KEYS environment variable is not set.")
    print(f"📋 Loaded {len(GEMINI_API_KEYS)} Gemini API key(s)")
    for i, k in enumerate(GEMINI_API_KEYS, 1):
        if k != k.strip() or len(k) < 30:
            print(f"⚠️  Key {i}/{len(GEMINI_API_KEYS)} looks malformed "
                  f"(len={len(k)}, has leading/trailing whitespace={k != k.strip()}) — check api_keys.txt encoding")
    pipeline = LegalRAGPipeline(
        chroma_path     = CHROMA_DB_PATH,
        gemini_api_keys = GEMINI_API_KEYS,
        embed_model     = EMBED_MODEL,
        device          = DEVICE,
    )
    print("✅ flowZint backend ready")
    yield
    print("flowZint backend shutting down")


# ── App ───────────────────────────────────────────────────────

app = FastAPI(
    title       = "flowZint Legal AI API",
    description = "RAG-powered Indian legal AI — Constitution + SC Judgments 1950–2024",
    version     = "1.0.0",
    lifespan    = lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins     = ["*"],
    allow_credentials = True,
    allow_methods     = ["*"],
    allow_headers     = ["*"],
)

@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return readable 422 errors showing exactly which field failed and why."""
    return JSONResponse(
        status_code = 422,
        content     = {
            "detail" : exc.errors(),
            "body"   : str(exc.body)[:500] if hasattr(exc, "body") else None,
        },
    )


# ── Request / Response schemas ────────────────────────────────

class ConversationMessage(BaseModel):
    role    : str
    content : str


class AttachmentInput(BaseModel):
    base64_data : str   # raw base64 — no data URI prefix
    mime_type   : str   # "application/pdf" | "image/jpeg" | "image/png" | "image/webp" | "image/gif"
    name        : str   # original filename for logging


class AskRequest(BaseModel):
    query: str = Field(
        default     = "",
        max_length  = 10000,
        description = "Legal question, document text, or citation to verify. "
                       "Can be empty if attachments are provided.",
        examples    = [
            "What are the fundamental rights under the Constitution of India?",
            "Is Kesavananda Bharati v. State of Kerala a real case?",
            "Summarise the right to privacy judgment.",
        ]
    )
    conversation_history: list[ConversationMessage] = Field(
        default_factory = list,
        description     = "Previous messages in the conversation (up to 20 turns)",
    )
    attachments: list[AttachmentInput] = Field(
        default_factory = list,
        description     = "PDF or image files attached by the user (base64 encoded)",
    )
    is_followup: bool = Field(
        default     = False,
        description = "Whether this is a follow-up question in a conversation",
    )

    def has_content(self) -> bool:
        return bool(self.query.strip()) or len(self.attachments) > 0


class AskResponse(BaseModel):
    answer       : str
    query_type   : str
    jurisdiction : str  = "INDIA"
    is_followup  : bool = False


class HealthResponse(BaseModel):
    status  : str
    message : str


class CollectionStats(BaseModel):
    constitution_docs : int
    judgment_docs     : int
    total_docs        : int


class APIKeyStatus(BaseModel):
    current_key_index : int
    total_keys        : int
    current_key       : str  # masked for security


# ── Endpoints ─────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health():
    """Check if the backend is running and the pipeline is loaded."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")
    return HealthResponse(status="ok", message="flowZint Legal AI is running")


@app.get("/collections", response_model=CollectionStats, tags=["System"])
async def collection_stats():
    """Return ChromaDB collection sizes."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")
    try:
        r = pipeline.retriever
        const_count = r.const_col.count()
        judg_count  = r.judg_col.count()
        return CollectionStats(
            constitution_docs = const_count,
            judgment_docs     = judg_count,
            total_docs        = const_count + judg_count,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api-key-status", response_model=APIKeyStatus, tags=["System"])
async def api_key_status():
    """Return current API key status (for monitoring key rotation)."""
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")
    try:
        current_idx = pipeline.current_key_index
        total_keys = len(pipeline.api_keys)
        current_key = pipeline.api_keys[current_idx]
        # Mask the key for security — show only first and last 4 chars
        masked_key = f"{current_key[:4]}...{current_key[-4:]}" if len(current_key) > 8 else "***"
        return APIKeyStatus(
            current_key_index = current_idx + 1,  # 1-indexed for user display
            total_keys        = total_keys,
            current_key       = masked_key,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ask", response_model=AskResponse, tags=["Legal AI"])
async def ask(request: AskRequest):
    """
    Main RAG endpoint.

    Accepts any legal query — question, citation check, document paste,
    bias audit, or summarisation request. Returns a verified answer with
    cited sources and a trust score.
    """
    if pipeline is None:
        raise HTTPException(status_code=503, detail="Pipeline not initialised")

    if not request.has_content():
        raise HTTPException(
            status_code = 400,
            detail      = "Request must include either a query or at least one attachment.",
        )

    try:
        history = [
            {"role": m.role, "content": m.content}
            for m in request.conversation_history
        ]
        attachments = [
            {"base64_data": a.base64_data, "mime_type": a.mime_type, "name": a.name}
            for a in request.attachments
        ]
        # Default query text when user attaches a file with no message
        query = request.query.strip() or "Please analyse this document and summarise its key points."
        result = pipeline.ask(query, history=history, attachments=attachments)
        return AskResponse(**result.to_dict())
    except Exception as e:
        print(f"❌ [/ask] Pipeline error: {e}")
        traceback.print_exc()   # full stack trace in Railway logs
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")