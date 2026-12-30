"""Authenticated HTTP inference API for a user's personal RID-GPT endpoint.

Run with: uvicorn rid_gpt_api:app --host 0.0.0.0 --port 8000
Set RID_GPT_CHECKPOINT, RID_GPT_API_TOKEN, and an exact RID_GPT_ALLOWED_ORIGINS list.
"""
from __future__ import annotations

import hmac
import os
from threading import Lock
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from rid_gpt.checkpoint import load_checkpoint
from rid_gpt.generation import generate
from rid_gpt.tokenizer import ByteTokenizer

CHECKPOINT = Path(os.environ.get("RID_GPT_CHECKPOINT", "artifacts/alice-baseline.json"))
MAX_HISTORY_TURNS = 6
MAX_MESSAGE_CHARS = 2000
model = None
load_error = None
inference_lock = Lock()

def parse_allowed_origins(value: str) -> list[str]:
    origins = [item.strip() for item in value.split(",") if item.strip()]
    if "*" in origins:
        raise ValueError("RID_GPT_ALLOWED_ORIGINS must use exact origins; wildcard CORS is forbidden.")
    for origin in origins:
        parsed = urlsplit(origin)
        local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        if (
            parsed.scheme not in ({"https", "http"} if local else {"https"})
            or not parsed.netloc
            or parsed.path
            or parsed.query
            or parsed.fragment
            or parsed.username
            or parsed.password
        ):
            raise ValueError(f"Invalid exact website origin in RID_GPT_ALLOWED_ORIGINS: {origin!r}")
    return origins


app = FastAPI(title="RID-GPT Personal API", version="0.2.0")
origins = parse_allowed_origins(os.environ.get("RID_GPT_ALLOWED_ORIGINS", ""))
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)


class Turn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=MAX_MESSAGE_CHARS)
    history: list[Turn] = Field(default_factory=list, max_length=MAX_HISTORY_TURNS * 2)
    max_new_tokens: int = Field(default=120, ge=1, le=256)


def require_personal_endpoint_auth(authorization: str | None) -> None:
    """Require the per-endpoint bearer secret; a URL is never an identity."""
    expected = os.environ.get("RID_GPT_API_TOKEN", "")
    if len(expected) < 32:
        raise HTTPException(
            status_code=503,
            detail="Personal endpoint authentication requires a configured token of at least 32 characters.",
        )
    scheme, separator, supplied = (authorization or "").partition(" ")
    if not separator or scheme.lower() != "bearer" or not hmac.compare_digest(supplied, expected):
        raise HTTPException(
            status_code=401,
            detail="A valid personal endpoint bearer token is required.",
            headers={"WWW-Authenticate": "Bearer"},
        )


@app.on_event("startup")
def load_model() -> None:
    global model, load_error
    try:
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(f"RID-GPT checkpoint not found: {CHECKPOINT}")
        model = load_checkpoint(CHECKPOINT)
        load_error = None
    except Exception as exc:  # expose status, not filesystem details, to clients
        model = None
        load_error = type(exc).__name__


@app.get("/health")
def health(authorization: str | None = Header(default=None)):
    require_personal_endpoint_auth(authorization)
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/api/chat")
def chat(
    request: ChatRequest,
    authorization: str | None = Header(default=None),
):
    require_personal_endpoint_auth(authorization)
    if model is None:
        raise HTTPException(status_code=503, detail="RID-GPT model is not loaded on the API server.")
    history = request.history[-MAX_HISTORY_TURNS * 2:]
    parts = [
        "You are RID-GPT, a helpful assistant. Answer clearly. If you do not know, say so.",
    ]
    for turn in history:
        parts.append(("User: " if turn.role == "user" else "RID-GPT: ") + turn.content)
    parts.append("User: " + request.message)
    parts.append("RID-GPT:")
    prompt = "\n".join(parts)

    tokenizer = ByteTokenizer()
    prompt_ids = tokenizer.encode(prompt)[-model.config.context_length:]
    try:
        # RID-GPT shares one in-memory model. Serialize generation so concurrent
        # requests cannot race while generate() switches the model's train/eval mode.
        with inference_lock:
            output = generate(model, prompt_ids, request.max_new_tokens)
        answer = tokenizer.decode(output[len(prompt_ids):]).strip()
    except Exception as exc:
        raise HTTPException(status_code=500, detail="RID-GPT generation failed.") from exc
    if not answer:
        answer = "I couldn't generate a response. Please try a shorter prompt."
    return {"answer": answer, "model": "RID-GPT", "model_generated": True}
