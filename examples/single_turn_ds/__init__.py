from .bigcodebench import BigCodeBench
from .medium import Medium


datasets_info = {
    "medium": {
        "task_desc": "document editing",
        "prompt_profile": "writing",
        "class": Medium,
    },
    "bigcodebench": {
        "task_desc": "code generation",
        "prompt_profile": "code",
        "class": BigCodeBench,
    },
}
