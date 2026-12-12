import os
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path
from typing import get_args

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, TypeAdapter

from .chat import ChatRequest, Mode, Profile, Reply
from .providers import EXAMPLES, ModelError, StaticModel, VllmModel

ROOT = Path(__file__).resolve().parent


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    name: str = Field(min_length=1)
    label: str | None = None
    modes: list[Mode] = Field(min_length=1)
    profile: Profile | None = None


class VllmSpec(ModelSpec):
    api_base: HttpUrl = Field(exclude=True)


def vllm_specs():
    path = os.getenv("DEMO_MODELS_FILE")
    if path:
        specs = TypeAdapter(list[VllmSpec]).validate_json(Path(path).read_bytes())
        if not specs or len({spec.name for spec in specs}) != len(specs):
            raise ValueError("Provide a nonempty list of models with unique names")
        return specs

    port = os.getenv("ASSISTANT_PORT", "8022")
    return [
        VllmSpec(
            name=os.getenv("ASSISTANT_MODEL_NAME", "Llama-3.1-8B-Instruct"),
            api_base=os.getenv("ASSISTANT_API_BASE", f"http://127.0.0.1:{port}/v1"),
            modes=list(get_args(Mode)),
        )
    ]


@asynccontextmanager
async def lifespan(app: FastAPI):
    backend = os.getenv("DEMO_BACKEND", "mock")
    models = {}
    async with AsyncExitStack() as stack:
        if backend == "mock":
            spec = ModelSpec(name=StaticModel.name, modes=list(get_args(Mode)))
            models[spec.name] = (spec, StaticModel())
        elif backend == "vllm":
            for spec in vllm_specs():
                client = await stack.enter_async_context(
                    httpx.AsyncClient(base_url=str(spec.api_base), timeout=120, trust_env=False)
                )
                models[spec.name] = (spec, VllmModel(client, spec.name))
        else:
            raise ValueError("DEMO_BACKEND must be mock or vllm")
        app.state.mock = backend == "mock"
        app.state.models = models
        yield


app = FastAPI(title="Back-Briefing", lifespan=lifespan)
app.mount("/assets", StaticFiles(directory=ROOT / "assets"), name="assets")


@app.get("/")
def index():
    return FileResponse(ROOT / "index.html")


@app.get("/api/config")
def config(request: Request):
    models = request.app.state.models
    return {
        "mock": request.app.state.mock,
        "model": next(iter(models)),
        "models": [spec.model_dump() for spec, _ in models.values()],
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
    models = request.app.state.models
    name = body.model
    if name is None and len(models) == 1:
        name = next(iter(models))
    if name not in models:
        raise HTTPException(422, "Select a configured model.")
    spec, provider = models[name]
    if body.mode not in spec.modes:
        raise HTTPException(422, "This model does not support the selected mode.")
    if spec.profile:
        if "profile" in body.model_fields_set and body.profile != spec.profile:
            raise HTTPException(422, "This model does not support the selected task type.")
        body.profile = spec.profile
    try:
        return await provider.reply(body)
    except ModelError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
