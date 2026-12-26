"""Constrained decoding for the tool-call envelope (P8 baseline arm).

Import-isolation: :mod:`src.kv.decoding.constrained` is stdlib-only (no
torch, no transformers) so that the state machine can be unit-tested without
the ML stack.  ``transformers`` is only needed by the *caller* that passes the
processor to ``model.generate(logits_processor=[...])``; the processor itself
is duck-typed and never imports the framework.
"""

from .constrained import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    ToolCallLogitsProcessor,
    build_tool_call_processor,
)
from .schema_constrained import (
    FullSchemaLogitsProcessor,
    build_full_schema_processor,
)

__all__ = [
    "ToolCallLogitsProcessor",
    "build_tool_call_processor",
    "FullSchemaLogitsProcessor",
    "build_full_schema_processor",
    "TOOL_CALL_OPEN",
    "TOOL_CALL_CLOSE",
]
