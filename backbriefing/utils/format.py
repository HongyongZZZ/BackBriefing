import re


def normalize_interaction_layer(interaction_layer: str) -> str:
    """Normalize the legacy ``brief`` name to ``task_brief``."""
    if interaction_layer == "brief":
        interaction_layer = "task_brief"
    if interaction_layer not in {"none", "task_brief"}:
        raise ValueError(
            "`interaction_layer` must be one of: none, brief, task_brief."
        )
    return interaction_layer


def format_interaction_layer_response(
    full_response: str,
    task_brief: str,
    interaction_layer: str = "task_brief",
) -> str:
    interaction_layer = normalize_interaction_layer(interaction_layer)
    if interaction_layer == "none":
        raise ValueError("Cannot format an interaction layer for `none`.")
    return (
        f"## full_response\n\n{str(full_response or '').strip()}\n\n"
        f"## task_brief\n\n{str(task_brief or '').strip()}"
    )


def parse_interaction_layer_response(
    response: str,
    interaction_layer: str = "task_brief",
) -> tuple[str, str] | None:
    if not isinstance(response, str) or not response:
        return None
    try:
        interaction_layer = normalize_interaction_layer(interaction_layer)
    except ValueError:
        return None
    if interaction_layer == "none":
        return None

    full_pattern = re.compile(r"(?m)^## full_response[ \t]*$")
    brief_pattern = re.compile(
        r"(?m)^(?:## task_brief(?:[ \t]+##)?[ \t]*"
        r"|### task_brief(?:[ \t]+.*)?[ \t]*)$"
    )
    full_matches = list(full_pattern.finditer(response))
    brief_matches = list(brief_pattern.finditer(response))
    if len(full_matches) != 1 or len(brief_matches) != 1:
        return None

    full_pos = full_matches[0].start()
    brief_pos = brief_matches[0].start()
    brief_is_level_two = response[brief_pos:].startswith("## ")
    level_two_headings = re.findall(r"(?m)^##(?!#).*?$", response)
    expected_headings = 2 if brief_is_level_two else 1
    if (
        response[:full_pos].strip()
        or full_pos >= brief_pos
        or len(level_two_headings) != expected_headings
    ):
        return None

    full_response = response[full_matches[0].end():brief_pos].strip()
    task_brief = response[brief_matches[0].end():].strip()
    if not full_response or not task_brief:
        return None
    return full_response, task_brief


def is_interaction_layer_format(
    response: str,
    interaction_layer: str = "task_brief",
) -> bool:
    return parse_interaction_layer_response(
        response,
        interaction_layer,
    ) is not None
