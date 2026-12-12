from backbriefing.utils.format import (
    format_interaction_layer_response,
    normalize_interaction_layer,
)


def parse_messages(messages, strip_sys_prompt=True):
    '''
    Args:
        messages: List[dict]
            List of dictionaries with keys 'role' and 'content'
            Example: messages = [{'role': 'user', 'content': 'Hello!'}, 
                                 {'role': 'assistant', 'content': 'Hi!'}, ...]
    '''
    if messages is None: return ''

    if strip_sys_prompt:
        messages = strip_system_prompt(messages)
    
    chat = "\n".join(
        f"**{m['role'].capitalize()}**: {m['content']}" for m in messages
    )

    return chat

def parse_messages_with_full_response(messages, strip_sys_prompt=True, interaction_layer="task_brief"):
    """
    Includes both the assistant's full response and interaction layer in the conversation history.
    """
    if messages is None: return ''
    interaction_layer = normalize_interaction_layer(interaction_layer)
    
    if strip_sys_prompt:
        messages = strip_system_prompt(messages)
    
    chat_parts = []
    for m in messages:
        role = m.get('role', '')
        content = m.get('content', '')
        full_response = m.get('full_response', '')
        original_text = m.get('original_text', '')
        
        if role == 'assistant' and original_text and content.strip() == original_text.strip():
            chat_parts.append(f"**{role.capitalize()}**: {content}")
        elif role == 'assistant' and full_response:
            formatted = format_interaction_layer_response(
                full_response,
                content,
                interaction_layer,
            )
            chat_parts.append(f"**{role.capitalize()}**: {formatted}")
        else:
            chat_parts.append(f"**{role.capitalize()}**: {content}")
    
    return "\n\n".join(chat_parts)

def strip_system_prompt(messages):
    '''
    Args:
        messages: List[dict]
            List of dictionaries with keys 'role' and 'content'
            Example: messages = [{'role': 'user', 'content': 'Hello!'}, 
                                 {'role': 'assistant', 'content': 'Hi!'}, ...]
    '''
    return [msg for msg in messages if msg['role'] != 'system']
