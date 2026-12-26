"""P5 prompt rendering primitives (Track B / P5b-2). Stdlib-only, no torch.

Why this module exists
----------------------
The P5b grid harness needs *deterministic, offline-testable* prompt rendering:
the item generator must be able to prove that an instruction leaks no tool name
(P5B_SPEC §5), and the grid harness (P5b-2 stage C) must render the same text for
every policy/`B` cell of one item.

Provenance (frozen, duplicated on purpose)
------------------------------------------
The instruction templates and the Hermes-3 function-calling protocol are
reproduced **verbatim** from the frozen Track A runs — the very literals that
``scripts/p5_spike.py`` uses for the S0/S3 evidence (whose log files are frozen
artefacts of that exact revision, so ``p5_spike.py`` is deliberately **not**
modified here). ``tests/test_p5_items.py`` asserts that every literal of this
module still appears byte-identically in ``scripts/p5_spike.py``, so the two
copies cannot silently drift.

Deliberate difference from the spike
-----------------------------------
``p5_spike.py`` puts **only the gold tool** into the ``<tools>`` block (it was a
pipeline check, not a measurement). The grid renders **all window tools**
(gold + distractor subset) in the frozen window order — that is the whole point
of the 40-tool distractor set (P5B_SPEC §4).

Format policy (recorded, not silently assumed)
---------------------------------------------
``tool_format="hermes"`` is the first-round configuration: P5B_SPEC §6 requires
"free generation (greedy, same protocol as Track A)", and Track A used the
Hermes/Nous ``<tool_call>`` protocol. The format is part of the cell
configuration and therefore enters ``config_digest`` (and the sidecar), exactly
like ``prefill_mode``/``chunk_size`` (P5_SPEC §16.12 A4-3).
"""

import json

__all__ = ["PYDANTIC_TOOL_SCHEMA", "INSTR", "INSTR_HERMES", "HERMES_SYSTEM",
           "HERMES_PREFIX", "FORMAT_TAIL_TEXT", "hints_for", "instruction",
           "tool_base_text", "hermes_tools_block", "build_prompt",
           "PROMPT_FORMATS", "HINT_STYLES", "typed_example_value",
           "typed_hints_for", "build_prompt_typed", "build_prompt_permuted",
           "build_prompt_format_tail", "SUFFIX_VARIANTS", "SUFFIX_TRUNC_LENGTHS",
           "SUFFIX_TRUNC_LENGTHS_F1B", "SUFFIX_VARIANTS_F1B",
           "SUFFIX_NOPYDANTIC_TEXT", "build_suffix_nopydantic_text",
           "SUFFIX_NEUTRAL_TARGET", "SUFFIX_WRAPPER", "truncate_tokens",
           "build_prompt_suffix"]

PYDANTIC_TOOL_SCHEMA = (
    '{"properties": {"arguments": {"title": "Arguments", "type": "object"}, '
    '"name": {"title": "Name", "type": "string"}}, "required": '
    '["arguments", "name"], "title": "FunctionCall", "type": "object"}')

INSTR = {
    "EN": ('Call the function {name} with {hints}. Reply with exactly one JSON '
           'object of the form {{"name": "<function>", "arguments": {{...}}}} '
           'and nothing else.'),
    "ZH": ('调用函数 {name}，参数为 {hints}。只回复一个 JSON 对象，形如 '
           '{{"name": "<函数名>", "arguments": {{...}}}}。'),
}

INSTR_HERMES = {"EN": "Call the function {name} with {hints}.",
                "ZH": "调用函数 {name}，参数为 {hints}。"}

# Hermes-3 function-calling protocol, reproduced verbatim from the template the
# frozen Track A runs used (Ollama hermes3 template layer, blob
# sha256:c7ec478a7939bd24...); the Nous format wraps the call in <tool_call>.
HERMES_SYSTEM = (
    "You are a function calling AI model. You are provided with function "
    "signatures within <tools></tools> XML tags. You may call one or more "
    "functions to assist with the user query. Don't make assumptions about "
    "what values to plug into functions. Here are the available tools: "
    "<tools>\n__TOOLS__\n  </tools> Use the following pydantic model json schema "
    "for each tool call you will make: " + PYDANTIC_TOOL_SCHEMA +
    " For each function call return a json object with function name and "
    "arguments within <tool_call></tool_call> XML tags as follows:\n"
    "<tool_call>\n{\"arguments\": <args-dict>, \"name\": <function-name>}\n"
    "</tool_call>")

HERMES_PREFIX = ("<|im_start|>system\n{system}<|im_end|>\n"
                 "<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")

#: The format/protocol block of ``HERMES_SYSTEM`` as a *separate* string.
#: Used by the P8 layout control (audit P1-14): the block normally sits at the
#: head of the system prompt (and is therefore evicted first at small budgets);
#: ``build_prompt_format_tail`` appends it to the user turn instead, so a
#: measurement can separate "the format instruction was evicted" from
#: "the model cannot produce the protocol at all".
_FORMAT_MARKER = "Use the following pydantic model json schema"
_FORMAT_START = HERMES_SYSTEM.index(_FORMAT_MARKER)
FORMAT_TAIL_TEXT = HERMES_SYSTEM[_FORMAT_START:]

PROMPT_FORMATS = {"plain": "plain", "hermes": "hermes_nous"}

#: hint rendering styles (P6-B1, ``docs/P6_SPEC.md`` §8 P6-E1).
#: ``frozen`` = the P5 placeholder convention (every value is a ``TEST-…``
#: string, even for typed parameters); ``typed`` = type-conform example values
#: (integers/numbers/booleans/enum members/arrays/objects are schema-valid,
#: strings keep the ``TEST-…`` convention).  The frozen path is untouched.
HINT_STYLES = ("frozen", "typed")

# Placeholders for the required arguments. Identical to the frozen spike: the
# values are *not* the measurement target, only the addressing is (P5_SPEC §5).
HINT_TEMPLATE = '{}="TEST-{}"'


def hints_for(tool):
    """Placeholder arguments for the tool's required parameters."""
    required = (tool.get("parameters", {}) or {}).get("required", []) or []
    return ", ".join(HINT_TEMPLATE.format(k, k.upper()) for k in required) \
        or "no arguments"


def _stable_int(key, purpose, modulo):
    """Deterministic small int from ``(purpose, key)`` (no salted ``hash()``)."""
    import hashlib
    payload = "p6typed|{}|{}".format(purpose, key).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:2], "big") % modulo


def typed_example_value(spec, key):
    """Type-conform example value for one parameter (P6-B1, deterministic).

    Rules (``docs/P6_SPEC.md`` §8 P6-E1): ``integer``/``number`` get a numeric
    value, ``enum`` gets a valid member, ``boolean`` gets a bool, ``array`` /
    ``object`` get an element-/key-conform value; plain ``string`` parameters
    keep the frozen ``TEST-…`` convention (synthetic, leak-free).  Values are
    derived from ``(spec, key)`` only, so they are stable across processes.
    """
    spec = spec or {}
    declared = spec.get("type")
    if isinstance(declared, (list, tuple)):
        declared = declared[0] if declared else None
    enum = spec.get("enum")
    if isinstance(enum, (list, tuple)) and enum:
        return enum[0]
    if declared == "integer":
        return 1 + _stable_int(key, "integer", 99)
    if declared == "number":
        return float(1 + _stable_int(key, "number", 99)) + 0.5
    if declared == "boolean":
        return _stable_int(key, "boolean", 2) == 0
    if declared == "array":
        items = spec.get("items")
        if isinstance(items, dict):
            return [typed_example_value(items, key)]
        return ["TEST-{}".format(str(key).upper())]
    if declared == "object":
        nested = spec.get("properties") or {}
        if nested:
            return {name: typed_example_value(sub, name)
                    for name, sub in nested.items()}
        return {}
    return "TEST-{}".format(str(key).upper())


def typed_hints_for(tool):
    """Type-conform example arguments for the tool's required parameters.

    Same shape as :func:`hints_for` (``k=<value>`` pairs), but every value is
    schema-valid for its declared type.  For plain ``string`` parameters the
    output is byte-identical to :func:`hints_for`.
    """
    schema = tool.get("parameters", {}) or {}
    required = schema.get("required", []) or []
    properties = schema.get("properties", {}) or {}
    parts = []
    for name in required:
        value = typed_example_value(properties.get(name), name)
        parts.append("{}={}".format(
            name, json.dumps(value, ensure_ascii=False)))
    return ", ".join(parts) or "no arguments"


def instruction(name, hints, lang):
    """The one-line instruction whose text must not leak other tool names."""
    return INSTR[lang].format(name=name, hints=hints)


def tool_base_text(tool, lang):
    """``<name>: <description> Parameters: <schema>`` (filler/schema block)."""
    desc = tool.get("description_{}".format(lang.lower()), "") or ""
    schema = json.dumps(tool.get("parameters", {}), ensure_ascii=False)
    return "{}: {} Parameters: {}".format(tool["name"], desc, schema)


def hermes_tools_block(window_tools):
    """All window tool signatures, exactly as the frozen template renders one."""
    lines = []
    for tool in window_tools:
        schema = {"type": "function", "function": {
            "name": tool["name"],
            "description": tool.get("description_en", ""),
            "parameters": tool.get("parameters", {})}}
        lines.append(json.dumps(schema, ensure_ascii=False))
    return "\n".join(lines)


def build_prompt(gold_tool, lang, window_tools, filler_blocks=(),
                 tool_format="hermes"):
    """Full prompt text for one item (format-aware, deterministic).

    ``window_tools`` is the ordered window (gold + distractor subset) as it
    appears in the prompt; ``filler_blocks`` are pre-rendered schema blocks used
    to reach the target length. Returns ``(text, prompt_format)`` where
    ``prompt_format`` is the frozen provenance label of the rendering path.
    """
    if tool_format not in PROMPT_FORMATS:
        raise ValueError(f"unknown tool_format: {tool_format!r}")
    if gold_tool not in list(window_tools):
        raise ValueError("gold_tool must be part of the window")
    hints = hints_for(gold_tool)
    if tool_format == "hermes":
        system = HERMES_SYSTEM.replace("__TOOLS__",
                                       hermes_tools_block(window_tools))
        user = "\n".join(list(filler_blocks) +
                         [INSTR_HERMES[lang].format(name=gold_tool["name"],
                                                    hints=hints)])
        return HERMES_PREFIX.format(system=system, user=user), PROMPT_FORMATS[tool_format]
    target = "{} Schema: {}".format(
        instruction(gold_tool["name"], hints, lang),
        tool_base_text(gold_tool, lang))
    return "\n".join(list(filler_blocks) + [target]), PROMPT_FORMATS[tool_format]


def build_prompt_typed(gold_tool, lang, window_tools, filler_blocks=(),
                       tool_format="hermes"):
    """Full prompt text with type-conform example values (P6-B1).

    Mirrors :func:`build_prompt` exactly, except the instruction hints come
    from :func:`typed_hints_for` instead of :func:`hints_for`.  The frozen
    function is untouched; the tool signatures, the filler blocks and the
    Hermes framing are identical, so the only difference between the two
    renderings is the example-value syntax in the one-line instruction.
    """
    if tool_format not in PROMPT_FORMATS:
        raise ValueError(f"unknown tool_format: {tool_format!r}")
    if gold_tool not in list(window_tools):
        raise ValueError("gold_tool must be part of the window")
    hints = typed_hints_for(gold_tool)
    if tool_format == "hermes":
        system = HERMES_SYSTEM.replace("__TOOLS__",
                                       hermes_tools_block(window_tools))
        user = "\n".join(list(filler_blocks) +
                         [INSTR_HERMES[lang].format(name=gold_tool["name"],
                                                    hints=hints)])
        return HERMES_PREFIX.format(system=system, user=user), PROMPT_FORMATS[tool_format]
    target = "{} Schema: {}".format(
        instruction(gold_tool["name"], hints, lang),
        tool_base_text(gold_tool, lang))
    return "\n".join(list(filler_blocks) + [target]), PROMPT_FORMATS[tool_format]


def build_prompt_permuted(gold_tool, lang, window_tools, filler_blocks=(),
                           tool_format="hermes", layout="schema_at_tail",
                           hint_style="typed"):
    """Render prompt with permuted spatial token layout (P8 Stage 1).

    Permutes the physical order of components while preserving byte-level
    tool signatures and task instructions:
      - ``standard``: System Tools -> Context Fillers -> User Query -> Assistant
      - ``schema_at_tail``: Context Fillers -> User Query -> Tail Tools -> Assistant
      - ``query_at_head``: Head User Query -> Context Fillers -> Tools -> Assistant
    """
    if layout == "standard":
        if hint_style == "typed":
            return build_prompt_typed(gold_tool, lang, window_tools,
                                      filler_blocks=filler_blocks,
                                      tool_format=tool_format)
        return build_prompt(gold_tool, lang, window_tools,
                            filler_blocks=filler_blocks,
                            tool_format=tool_format)

    if tool_format not in PROMPT_FORMATS:
        raise ValueError(f"unknown tool_format: {tool_format!r}")
    if gold_tool not in list(window_tools):
        raise ValueError("gold_tool must be part of the window")

    hints = typed_hints_for(gold_tool) if hint_style == "typed" else hints_for(gold_tool)
    instr = INSTR_HERMES[lang].format(name=gold_tool["name"], hints=hints)
    tools_xml = "<tools>\n" + hermes_tools_block(window_tools) + "\n  </tools>"

    if tool_format == "hermes":
        system_base = HERMES_SYSTEM.replace("<tools>\n__TOOLS__\n  </tools> ", "").replace(
            "within <tools></tools> XML tags", "within <tools></tools> XML tags provided in the user context"
        )
        if layout == "schema_at_tail":
            # Schemas moved to the tail immediately before the assistant prompt
            system = system_base
            user_parts = list(filler_blocks) + [instr, "Available tools:\n" + tools_xml]
            user = "\n".join(user_parts)
            return HERMES_PREFIX.format(system=system, user=user), f"p8_permuted_{layout}"
        elif layout == "query_at_head":
            # User query moved to the head inside system/initial block
            system = f"Task: {instr}\n" + HERMES_SYSTEM.replace("__TOOLS__", hermes_tools_block(window_tools))
            user = "\n".join(list(filler_blocks) + ["Execute the task defined above."])
            return HERMES_PREFIX.format(system=system, user=user), f"p8_permuted_{layout}"
        else:
            raise ValueError(f"unknown layout: {layout!r}")

    raise NotImplementedError(f"permuted layout not implemented for {tool_format}")


#: §7.24 mechanism variants.  ``std``/``fmtail`` are the frozen layouts; the
#: other four move exactly one component (format block / instruction / catalog)
#: and are only defined for the two Hermes surfaces.
MECHANISM_VARIANTS = ("std", "fmtail", "instrhead", "fmtail_instrhead",
                      "noenv", "nofill")

#: Neutral filler for the ``nofill`` variant.  The frozen P5/B2 filler is a
#: cyclic repetition of ``tool_base_text`` blocks, i.e. it *contains* the tool
#: schemas; removing only the ``<tools>`` block would therefore not remove any
#: information (§7.24 Amendment A2).  ``nofill`` replaces the filler with this
#: neutral text (token-matched by the caller), so the schema text disappears.
NEUTRAL_FILLER = ("Background context. This paragraph contains no tool "
                  "signatures and no task information; it only fills the "
                  "context window. " * 3).strip()

#: The decoder prefix used by ``prefix8`` (continued right after
#: ``<|im_start|>assistant\n``).  The token count is measured, not asserted.
MECHANISM_PREFIX_TEXT = '<tool_call>\n{"name": "'


def _system_without_format(window_tools):
    """Hermes system text with the format block removed (tools stay)."""
    head = HERMES_SYSTEM[:HERMES_SYSTEM.index(_FORMAT_MARKER)].rstrip()
    return head.replace("__TOOLS__", hermes_tools_block(window_tools))


def build_prompt_mechanism(gold_tool, lang, window_tools, filler_blocks=(),
                           variant="std", prefix=False):
    """§7.24 prompt variants (mechanism program, pre-registered 2026-11-06).

    ``variant`` is one of :data:`MECHANISM_VARIANTS`; ``prefix`` appends
    :data:`MECHANISM_PREFIX_TEXT` after the assistant header (priming arm, no
    grammar constraint).  The frozen renderers are called unchanged for
    ``std``/``fmtail``; every other branch only reorders components, so the
    tool bytes and the typed hints stay identical.
    """
    if variant not in MECHANISM_VARIANTS:
        raise ValueError(f"unknown mechanism variant: {variant!r}")
    if gold_tool not in list(window_tools):
        raise ValueError("gold_tool must be part of the window")
    filler = list(filler_blocks)
    hints = typed_hints_for(gold_tool)
    instr = INSTR_HERMES[lang].format(name=gold_tool["name"], hints=hints)

    if variant == "std":
        text, prompt_format = build_prompt_typed(
            gold_tool, lang, window_tools, filler_blocks=filler,
            tool_format="hermes")
    elif variant == "fmtail":
        text, prompt_format = build_prompt_format_tail(
            gold_tool, lang, window_tools, filler_blocks=filler,
            tool_format="hermes")
    elif variant == "instrhead":
        system = HERMES_SYSTEM.replace("__TOOLS__",
                                       hermes_tools_block(window_tools))
        user = "\n".join([instr] + filler)
        text = HERMES_PREFIX.format(system=system, user=user)
        prompt_format = "p8_mechanism_instrhead"
    elif variant == "fmtail_instrhead":
        system = _system_without_format(window_tools)
        user = "\n".join([instr] + filler + [FORMAT_TAIL_TEXT])
        text = HERMES_PREFIX.format(system=system, user=user)
        prompt_format = "p8_mechanism_fmtail_instrhead"
    elif variant == "noenv":
        system = _system_without_format(window_tools)
        user = "\n".join(filler + [instr])
        text = HERMES_PREFIX.format(system=system, user=user)
        prompt_format = "p8_mechanism_noenv"
    else:  # nofill
        system = HERMES_SYSTEM.replace("<tools>\n__TOOLS__\n  </tools>",
                                       "<tools>\n  </tools>")
        user = "\n".join(filler + [instr])
        text = HERMES_PREFIX.format(system=system, user=user)
        prompt_format = "p8_mechanism_nofill"

    if prefix:
        text = text + MECHANISM_PREFIX_TEXT
        prompt_format += "_prefix"
    return text, prompt_format


def build_prompt_format_tail(gold_tool, lang, window_tools, filler_blocks=(),
                             tool_format="hermes"):
    """Hermes prompt with the *format instruction* moved to the end.

    P8 layout control (audit finding P1-14).  The standard Hermes surface puts
    the pydantic/protocol block in the **system** turn, i.e. at the head of the
    sequence; at ``B=128`` that block is evicted, so the model no longer sees
    which envelope it must produce.  This variant keeps the tool catalogue in
    the system turn (the catalogue is *not* what the task asks for -- the task
    statement carries the gold name and values) and appends the format block to
    the **user** turn, immediately *before* the one-line task statement, so both
    the format cue and the task statement fall into the retained tail.

    Everything else (byte-level tool signatures, typed hints, Hermes prefix)
    is identical to :func:`build_prompt_typed`; the only changed factor is the
    physical position of the format block.
    """
    if tool_format != "hermes":
        raise NotImplementedError(
            f"format-tail layout not implemented for {tool_format}")
    if gold_tool not in list(window_tools):
        raise ValueError("gold_tool must be part of the window")
    marker = _FORMAT_MARKER
    if marker not in HERMES_SYSTEM:
        raise AssertionError("HERMES_SYSTEM no longer carries the format block")
    system = HERMES_SYSTEM[:HERMES_SYSTEM.index(marker)].rstrip().replace(
        "__TOOLS__", hermes_tools_block(window_tools))
    hints = typed_hints_for(gold_tool)
    instruction = INSTR_HERMES[lang].format(name=gold_tool["name"], hints=hints)
    user = "\n".join(list(filler_blocks) + [FORMAT_TAIL_TEXT, instruction])
    return HERMES_PREFIX.format(system=system, user=user), \
        "p8_permuted_format_tail"


# --- §7.26 F1: suffix sufficiency (pre-registered 2026-11-07) --------------
#: The suffix variants of ``docs/P8_SPEC.md`` §7.26.2.  ``suffix_trunc`` is a
#: family of its own (parameterised by ``trunc_tokens``) and is therefore not
#: listed here.
SUFFIX_VARIANTS = ("suffix", "suffix_neutral", "suffix_shuffled",
                   "suffix_noformat")
#: Truncation lengths of the exemplar block (``suffix_trunc{m}``).
SUFFIX_TRUNC_LENGTHS = (8, 16, 32, 64)
#: Token target of the length-matched control (``suffix_neutral``).
SUFFIX_NEUTRAL_TARGET = 2048

#: The user-only chat segment.  ``suffix`` renders **no** system turn (that is
#: the manipulation), so the wrapper cannot go through ``HERMES_PREFIX``
#: unchanged; it is the user segment of it, byte for byte.
#: ``tests/test_p8_suffix_prompts.py`` pins the equality
#: ``SUFFIX_WRAPPER.format(user=U)`` == the user segment of
#: ``HERMES_PREFIX.format(system=S, user=U)``.
SUFFIX_WRAPPER = ("<|im_start|>user\n{user}<|im_end|>\n"
                  "<|im_start|>assistant\n")

#: §7.28 F1b: the denser truncation grid (16-token resolution above 32).
SUFFIX_TRUNC_LENGTHS_F1B = (48, 80, 96)
#: §7.28 F1b: the exemplar with **only** the pydantic-schema sentence removed.
#: Isolates the *content* of the prelude from the *length* of the exemplar:
#: the remaining text is the protocol sentence plus the ``<tool_call>`` example.
_PYDANTIC_OPEN = "Use the following pydantic model json schema"
_PYDANTIC_CLOSE = "For each function call return"


def build_suffix_nopydantic_text():
    """``FORMAT_TAIL_TEXT`` without the pydantic sentence (byte-exact cut)."""
    text = FORMAT_TAIL_TEXT
    start = text.index(_PYDANTIC_OPEN)
    end = text.index(_PYDANTIC_CLOSE)
    return text[:start] + text[end:]


SUFFIX_NOPYDANTIC_TEXT = build_suffix_nopydantic_text()
#: §7.28 F1b adds one more whole-exemplar variant; the §7.26 list stays frozen
#: so that the preregistered surfaces of F1 cannot drift silently.
SUFFIX_VARIANTS_F1B = ("suffix_nopydantic",)


def _suffix_body(filler_blocks, exemplar, instruction):
    """filler (optional) + exemplar (optional) + task line, in that order."""
    parts = list(filler_blocks)
    if exemplar:
        parts.append(exemplar)
    parts.append(instruction)
    return "\n".join(parts)


def truncate_tokens(tokenizer, text, m, from_end=True):
    """Keep the first/last ``m`` tokens of ``text``; return text + drift.

    ``decode(ids[-m:])`` re-encodes to a slightly different token count (BPE
    boundary effects, ~0-3 tokens), so the *measured* prompt is the re-decoded
    text and the drift is recorded instead of being silently ignored.  The
    artifact stores ``text`` and ``tokens_reencoded``; the analysis uses the
    ledger's ``prompt_tokens``, never this helper's estimate.
    """
    if m <= 0:
        raise ValueError("truncation length must be positive")
    ids = tokenizer(text)["input_ids"]
    kept = ids[-m:] if from_end else ids[:m]
    decoded = tokenizer.decode(kept, skip_special_tokens=False)
    reencoded = len(tokenizer(decoded)["input_ids"])
    return {"text": decoded, "tokens_original": len(ids),
            "tokens_kept_ids": len(kept), "tokens_reencoded": reencoded,
            "drift": reencoded - len(kept), "ids": list(kept)}


def build_prompt_suffix(gold_tool, lang, window_tools, variant="suffix", *,
                        tokenizer=None, trunc_tokens=None, pad_tokens=0,
                        neutral_block=NEUTRAL_FILLER, max_pad_blocks=512):
    """§7.26.2 suffix prompts: no system turn, no catalogue, no filler.

    ``suffix``            format exemplar + task line (≈150 tokens)
    ``suffix_neutral``    neutral filler + exemplar + task line, padded to
                          ``pad_tokens`` (the length-matched control)
    ``suffix_shuffled``   task line **before** the exemplar
    ``suffix_noformat``   task line only (no exemplar)
    ``suffix_trunc``      exemplar truncated to its last ``trunc_tokens``
                          tokens (``m`` in :data:`SUFFIX_TRUNC_LENGTHS`)

    ``tokenizer`` is required for the two variants that need a token count
    (``suffix_neutral`` padding, ``suffix_trunc``).  The caller renders the
    suffix explicitly, so the frozen renderers stay untouched.
    """
    is_trunc = variant == "suffix_trunc"
    if (variant not in SUFFIX_VARIANTS and variant not in SUFFIX_VARIANTS_F1B
            and not is_trunc):
        raise ValueError(f"unknown suffix variant: {variant!r}")
    if gold_tool not in list(window_tools):
        raise ValueError("gold_tool must be part of the window")

    hints = typed_hints_for(gold_tool)
    instruction = INSTR_HERMES[lang].format(name=gold_tool["name"], hints=hints)
    exemplar = FORMAT_TAIL_TEXT
    prompt_format = "p8_suffix_" + (f"trunc{trunc_tokens}" if is_trunc
                                    else variant)
    shuffled = variant == "suffix_shuffled"

    if is_trunc:
        if tokenizer is None:
            raise ValueError("suffix_trunc needs a tokenizer")
        if trunc_tokens is None:
            raise ValueError("suffix_trunc needs trunc_tokens")
        exemplar = truncate_tokens(tokenizer, exemplar, int(trunc_tokens))["text"]
    elif variant == "suffix_noformat":
        exemplar = None
    elif variant == "suffix_nopydantic":
        exemplar = SUFFIX_NOPYDANTIC_TEXT

    def render(blocks):
        if shuffled:
            return SUFFIX_WRAPPER.format(
                user="\n".join([instruction, FORMAT_TAIL_TEXT]))
        return SUFFIX_WRAPPER.format(
            user=_suffix_body(blocks, exemplar, instruction))

    if pad_tokens:
        if tokenizer is None:
            raise ValueError("padding needs a tokenizer")
        blocks = []
        for _ in range(int(max_pad_blocks)):
            text = render(blocks)
            if len(tokenizer(text)["input_ids"]) >= int(pad_tokens):
                return text, prompt_format
            blocks.append(neutral_block)
        raise ValueError(
            f"{variant}: {int(max_pad_blocks)} neutral blocks did not reach "
            f"{int(pad_tokens)} tokens; enlarge max_pad_blocks")

    return render([]), prompt_format

