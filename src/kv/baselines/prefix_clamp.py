"""Protocol Envelope Prefix Clamping & Guided Decoding (P8 Stage 1).

Provides utilities to clamp the initial output tokens into valid protocol envelopes,
eliminating the prose/Python escape route under heavy KV cache eviction.

Supported protocols:
  - 'hermes': NousResearch Hermes-3 (<tool_call> XML envelope)
  - 'mistral': Mistral-7B-Instruct-v0.3 ([TOOL_CALLS] JSON list)
  - 'granite': IBM Granite-3.1 (raw JSON object)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

PROTOCOL_SHELL_PREFIXES: Dict[str, str] = {
    "hermes": "<tool_call>\n{\"name\": \"",
    "mistral": "[TOOL_CALLS] [{\"name\": \"",
    "granite": "{\"name\": \"",
}

PROTOCOL_TOOL_PREFIXES: Dict[str, str] = {
    "hermes": "<tool_call>\n{{\"name\": \"{name}\", \"arguments\": {{",
    "mistral": "[TOOL_CALLS] [{{\"name\": \"{name}\", \"arguments\": {{",
    "granite": "{{\"name\": \"{name}\", \"arguments\": {{",
}


def get_protocol_prefix(protocol: str, tool_name: Optional[str] = None) -> str:
    """Return the forced prefix string for a protocol and optional tool name.

    If tool_name is None, returns the envelope shell up to the start of the function name.
    If tool_name is provided, returns the prefix up to the opening of the arguments dictionary.
    """
    proto = protocol.lower()
    if tool_name:
        template = PROTOCOL_TOOL_PREFIXES.get(proto, PROTOCOL_TOOL_PREFIXES["hermes"])
        return template.format(name=tool_name)
    return PROTOCOL_SHELL_PREFIXES.get(proto, PROTOCOL_SHELL_PREFIXES["hermes"])


def reconstruct_full_output(raw_generated_text: str, prefix_text: str) -> str:
    """Combines clamped prefix and generated continuation into a complete candidate output.

    If the generated text already contains the prefix (e.g. if the generator included it),
    avoids duplicate concatenation.
    """
    if not prefix_text:
        return raw_generated_text
    if not raw_generated_text:
        return prefix_text
    if raw_generated_text.startswith(prefix_text):
        return raw_generated_text
    raw = raw_generated_text.strip()
    pref = prefix_text.strip()
    if pref and raw.startswith(pref):
        return raw_generated_text
    return prefix_text + raw_generated_text
