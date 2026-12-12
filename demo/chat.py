"""Chat contract and the repository's three interaction policies."""

import re
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

PROMPTS = Path(__file__).resolve().parents[1] / "backbriefing" / "prompts"
PROACTIVE = (PROMPTS / "proactive_questioning/proactive_system.txt").read_text(
    encoding="utf-8"
)
BRIEF = {
    profile: (PROMPTS / f"backbriefing/system_{profile}.txt").read_text(
        encoding="utf-8"
    )
    for profile in ("writing", "code")
}


class Message(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=32000)


Mode = Literal["base", "proactive", "brief"]
Profile = Literal["writing", "code"]


class ChatRequest(BaseModel):
    model: str | None = None
    mode: Mode
    profile: Profile = "writing"
    messages: list[Message] = Field(min_length=1, max_length=61)

    @model_validator(mode="after")
    def validate_history(self):
        if len(self.messages) % 2 == 0 or any(
            msg.role != ("assistant" if i % 2 else "user")
            for i, msg in enumerate(self.messages)
        ):
            raise ValueError("Expected alternating messages ending with a user turn")
        return self

    def model_messages(self):
        messages = [msg.model_dump() for msg in self.messages]
        if self.mode == "base":
            system = "Respond in English. Answer the user directly."
        elif self.mode == "brief":
            system = BRIEF[self.profile] + (
                "\n\nWrite in English, preserving the exact English Markdown headings. "
                "Under ## full_response, write the complete requested deliverable FIRST. "
                "Never leave this section blank. Mark missing facts (such as a venue) as [TBD]. "
                "Only AFTER the entire deliverable, write ## task_brief and its three subsections."
            )
        elif len(self.messages) == 1:
            system = PROACTIVE + (
                "\n\nFor this first turn, reply ONLY with one short, specific clarification "
                "question in English. Ask about the most relevant missing detail. "
                "Do not draft an answer yet or invent facts."
            )
        else:
            system = PROACTIVE + (
                "\n\nUse the user's clarification to give the requested answer now. "
                "Write in English and use placeholders for unknown details."
            )
        messages.insert(0, {"role": "system", "content": system})
        return messages


class Brief(BaseModel):
    progress: str
    checks: list[str]
    next_step: str


class Reply(BaseModel):
    content: str  # Original assistant message for subsequent turns.
    task_brief: Brief | None = None
    full_response: str | None = None
    suggestion: str | None = None


# Parse all five headings together. Never hide text when the model misses one.
SECTIONS = re.compile(
    r"^## full_response[ \t]*\n(.+?)"
    r"^## task_brief\s+"
    r"^### Task Advancement[ \t]*\n(.+?)"
    r"^### User-Concern Checklist[ \t]*\n(.+?)"
    r"^### Next Step Suggestions[ \t]*\n(.+)",
    re.MULTILINE | re.DOTALL,
)


def parse_reply(mode: str, content: str) -> Reply:
    reply = Reply(content=content)
    if mode != "brief":
        return reply
    match = SECTIONS.fullmatch(content.strip().replace("\r\n", "\n"))
    if not match:
        return reply
    full, progress, checklist, step = (part.strip() for part in match.groups())
    checks = [
        re.sub(r"^[-*+]\s+", "", line.strip())
        for line in checklist.splitlines()
        if line.strip()
    ]
    if full and progress and checks and step:
        reply.task_brief = Brief(progress=progress, checks=checks, next_step=step)
        reply.full_response = full
    return reply
