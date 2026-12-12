from backbriefing.utils.format import parse_interaction_layer_response


def extract_markdown_sections(text: str) -> dict[str, str | bool]:
    """Extract the canonical full response and task brief."""
    original_text = str(text or "").strip()
    parsed = parse_interaction_layer_response(original_text)
    if parsed is None:
        return {
            "full_response": original_text,
            "interaction_content": original_text,
            "original_text": original_text,
            "format_valid": False,
        }

    full_response, task_brief = parsed
    return {
        "full_response": full_response,
        "interaction_content": task_brief,
        "original_text": original_text,
        "format_valid": True,
    }
