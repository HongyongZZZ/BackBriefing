import os
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .chat import ChatRequest, Reply
from .providers import EXAMPLES, ModelError, StaticModel, VllmModel

ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app: FastAPI):
    backend = os.getenv("DEMO_BACKEND", "mock")
    if backend == "mock":
        app.state.model = StaticModel()
        yield
    elif backend == "vllm":
        port = os.getenv("ASSISTANT_PORT", "8022")
        base_url = os.getenv("ASSISTANT_API_BASE", f"http://127.0.0.1:{port}/v1")
        name = os.getenv("ASSISTANT_MODEL_NAME", "Llama-3.1-8B-Instruct")
        async with httpx.AsyncClient(
            base_url=base_url, timeout=120, trust_env=False
        ) as client:
            app.state.model = VllmModel(client, name)
            yield
    else:
        raise ValueError("DEMO_BACKEND must be mock or vllm")


app = FastAPI(title="Back-Briefing", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/api/config")
def config(request: Request):
    model = request.app.state.model
    return {
        "mock": isinstance(model, StaticModel),
        "model": model.name,
        "examples": [
            {
                "title": ex["title"],
                "prompt": ex["prompt"],
                "profile": ex.get("profile", "writing"),
            }
            for ex in EXAMPLES
        ],
    }


@app.post("/api/chat")
async def chat(body: ChatRequest, request: Request) -> Reply:
    try:
        return await request.app.state.model.reply(body)
    except ModelError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
