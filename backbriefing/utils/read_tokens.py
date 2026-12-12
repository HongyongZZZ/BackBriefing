from typing import Any, Dict, List

import tiktoken


def num_tokens_from_string(
    string: str,
    encoding_name: str = "cl100k_base",
) -> int:
    """Return the approximate token count for a string."""
    encoding = tiktoken.get_encoding(encoding_name)
    return len(encoding.encode(string, disallowed_special=()))


def assistant_read_token_amount(
    messages: List[Dict[str, Any]],
    encoding_name: str = "cl100k_base",
) -> float:
    """Count assistant text visible to the user, in thousands of tokens."""
    assistant_text = " ".join(
        message.get("original_text") or message.get("content", "")
        if message.get("used_full_response", False)
        else message.get("content", "")
        for message in messages
        if message.get("role") == "assistant"
    )
    return num_tokens_from_string(assistant_text, encoding_name) / 1000.0
