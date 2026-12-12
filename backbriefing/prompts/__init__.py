import os
from pathlib import Path


PROMPT_DIR = Path(__file__).resolve().parent
BACKBRIEFING_PROMPT_DIR = PROMPT_DIR / "backbriefing"


def _read_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8")


TERMINATION_SIGNAL = os.getenv(
    "BACKBRIEFING_TERMINATION_SIGNAL",
    "[[TERMINATE CHAT]]",
)

PROACTIVE_SYSTEM_PROMPT = _read_prompt(PROMPT_DIR / "proactive_system.txt")
USER_SIMULATOR_PROMPT = _read_prompt(PROMPT_DIR / "user_simulator.txt")
EXTRACT_MULTITURN_COMPLETION_PROMPT = _read_prompt(
    PROMPT_DIR / "extract_multiturn_completion.txt"
)

TASK_BRIEF_SYSTEM_PROMPTS = {
    "code": _read_prompt(BACKBRIEFING_PROMPT_DIR / "system_code.txt"),
    "writing": _read_prompt(BACKBRIEFING_PROMPT_DIR / "system_writing.txt"),
}
INITIAL_USER_REQUEST_PROMPT = _read_prompt(
    BACKBRIEFING_PROMPT_DIR / "initial_user_request.txt"
)
TASK_BRIEF_ASSESSMENT_PROMPT = _read_prompt(
    BACKBRIEFING_PROMPT_DIR / "brief_assessment.txt"
)
FULL_RESPONSE_ASSESSMENT_PROMPT = _read_prompt(
    BACKBRIEFING_PROMPT_DIR / "full_response_assessment.txt"
)
TASK_BRIEF_EXTRACT_COMPLETION_PROMPT = _read_prompt(
    BACKBRIEFING_PROMPT_DIR / "extract_completion.txt"
)


def get_task_brief_system_prompt(
    prompt_profile: str | None = None,
    task_desc: str | None = None,
) -> str:
    if prompt_profile and prompt_profile != "auto":
        profile = prompt_profile
    elif task_desc and "code" in task_desc.lower():
        profile = "code"
    else:
        profile = "writing"

    try:
        return TASK_BRIEF_SYSTEM_PROMPTS[profile]
    except KeyError as exc:
        raise ValueError(
            f"Unknown task-brief prompt profile: {profile}. "
            f"Available profiles: {list(TASK_BRIEF_SYSTEM_PROMPTS)}"
        ) from exc
