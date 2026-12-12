"""Model transports. Both return the same chat response contract."""

import json
from pathlib import Path

import httpx

from .chat import ChatRequest, Reply, parse_reply

EXAMPLES = json.loads(
    Path(__file__).with_name("examples.json").read_text(encoding="utf-8")
)


class ModelError(Exception):
    pass


class StaticModel:
    name = "mock"

    async def reply(self, chat: ChatRequest) -> Reply:
        first = chat.messages[0].content
        item = next((ex for ex in EXAMPLES if ex["prompt"] == first), None)
        follow_up = len(chat.messages) > 1
        if item and chat.mode == "proactive" and not follow_up:
            return Reply(content=item["question"], suggestion=item["detail"])
        if item:
            detail = chat.messages[-1].content if follow_up else "[TBD]"
            if item.get("profile") == "code" and (
                not follow_up or not detail.isidentifier()
            ):
                detail = item["detail"]
            full = item["answer"].replace("{detail}", detail)
            progress, checks, step = item["progress"], item["checks"], item["next"]
            if follow_up and item.get("profile") != "code":
                progress = "I added the detail you provided to the sample draft."
                step = "Check the new detail before sharing the draft."
        else:
            if chat.mode == "proactive" and not follow_up:
                return Reply(content="What format would you prefer?", suggestion="A bulleted list")
            full = "This is a sample response. Select + to try a writing or coding example."
            progress = "The chat service received your message in demo mode."
            checks = ["Your message reached the server.", "No model was called."]
            step = "Select + and choose an example to see a full response."
        if chat.mode != "brief":
            return Reply(content=full)
        checklist = "\n".join(f"- {line}" for line in checks)
        return parse_reply(
            chat.mode,
            (
                f"## full_response\n\n{full}\n\n## task_brief\n\n"
                f"### Task Advancement\n{progress}\n\n"
                f"### User-Concern Checklist\n{checklist}\n\n"
                f"### Next Step Suggestions\n{step}"
            ),
        )


class VllmModel:
    def __init__(self, client: httpx.AsyncClient, name: str):
        self.client = client
        self.name = name

    async def reply(self, chat: ChatRequest) -> Reply:
        try:
            response = await self.client.post(
                "chat/completions",
                json={
                    "model": self.name,
                    "messages": chat.model_messages(),
                    "temperature": 0.25,
                    "max_tokens": 2048,
                },
            )
            response.raise_for_status()
            choice = response.json()["choices"][0]
            content = choice["message"]["content"]
            if not isinstance(content, str) or not content.strip():
                raise ModelError("The model returned no text. Please try again.")
            if choice.get("finish_reason") == "length":
                raise ModelError("The response hit the length limit. Try a narrower request.")
        except httpx.TimeoutException as exc:
            raise ModelError("The model timed out. Please try again.") from exc
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 400:
                raise ModelError(
                    "The model rejected the request. Try a shorter message or start a new chat."
                ) from exc
            raise ModelError("Model request failed. Check the model name and server settings.") from exc
        except httpx.RequestError as exc:
            raise ModelError("Could not reach the model. Check the vLLM server.") from exc
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise ModelError("The model server returned invalid data.") from exc
        return parse_reply(chat.mode, content.strip())
