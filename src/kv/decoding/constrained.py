"""Schema-directed constrained decoding for the Phase 8 baseline (P8, WP3).

What this is
------------
The P8 matrix compares *cache* policies.  One arm is a **decoding-side**
baseline: *constrained decoding*, i.e. the decoder is not allowed to break the
tool-call protocol.  The scientific point of the arm is narrow and explicit:

* constrained decoding can guarantee the **protocol envelope** (a parseable
  ``<tool_call>`` block) and can guarantee that the **tool name is one of the
  tools the prompt advertises**;
* it cannot restore the **argument values**, because the values are *not* in
  the cache any more - the schema the model must copy has been evicted.

So the arm must never see the gold answer: its only knowledge is the list of
tool names of the *prompt* (``<tools>`` block).  The unit test
``tests/test_p8_constrained_decoding.py`` asserts exactly that.

Scope of the guarantee (documented deviation)
---------------------------------------------
The Hermes protocol asks for ``{"arguments": {...}, "name": "<fn>"}``
(``src/kv/prompts.py``), so the constraint follows that order:

1. the envelope prefix ``<tool_call>\\n{"arguments": {`` is forced;
2. the argument body is **model generated** (free text) until the braces
   balance;
3. the name field ``, "name": "`` is written by the model under a **prefix
   language** that only admits texts which can still become a legal name
   field (the key must be a prefix of ``name`` and may only be closed once it
   is complete);
4. the tool name is restricted to the advertised tools;
5. the tail ``"}\\n</tool_call>`` is forced and the generation ends with EOS.

The argument body is **not** validated against a JSON schema (that would be
schema-directed *and* value-directed); the parse rate of the arm is measured
afterwards and reported (the ``S`` endpoint).  This is the "schema-directed
constrained decoding" variant named as the fallback in the Phase 8 plan
(risk R4), not a full grammar-constrained decoder.

**The processor never raises because of the model's output.**  A model that
leaves the legal path (for example by closing the argument object twice)
ends the generation (EOS) instead of aborting the measurement; the resulting
text is then scored by the frozen parser, so the failure shows up honestly in
the ``S`` endpoint instead of disappearing into an infrastructure error.  This
was not a theoretical concern: the first real run crashed on a model that
typed a degenerate name field (``"n: ``), which the former lenient prefix
language had wrongly admitted.

The processor follows the transformers contract: the **first** call fixes the
prompt length, everything after it is the assistant text.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence

__all__ = [
    "TOOL_CALL_OPEN",
    "TOOL_CALL_CLOSE",
    "ToolCallLogitsProcessor",
    "build_tool_call_processor",
]

TOOL_CALL_OPEN = "<tool_call>"
TOOL_CALL_CLOSE = "</tool_call>"

#: What the processor forces around the model-generated parts.
PREFIX_TEXT = TOOL_CALL_OPEN + '\n{"arguments": {'
#: The name field.  A regex (not a fixed string), because the model may put
#: whitespace or a different spacing before the key; the *key* itself is
#: fixed, because the frozen parser reads ``name``.
NAME_FIELD_RE = re.compile(r'\s*,\s*"name"\s*:\s*"')
#: The lenient variant: every optional part of the name field may be missing,
#: and the key itself may be typed in pieces.  A text matches it **fully**
#: iff it can still become a valid name field - that is the condition a
#: token must satisfy to be allowed.
NAME_FIELD_LENIENT_RE = re.compile(
    r'\s*,?\s*(?:"name"|"n(?:a(?:m(?:e)?)?)?|")?\s*(?::\s*"?)?')
#: The **correct** prefix language of the name field.
#:
#: The former lenient regex had a hole: it accepted a *truncated* key
#: followed by the colon (``"n: ``), which locks the name to ``n`` - a value
#: that is not a tool name and that no token can continue.  The real
#: measurement hit exactly that case (see
#: ``audit/P8_PHASE8_REAL_MEASUREMENT_20261028.md`` §5c).  The prefix language
#: below closes the hole: the key must be a prefix of ``name`` and may only be
#: closed when it is complete.
NAME_FIELD_CHARS = set(', \t\r\n"name:') | set("name")
TAIL_TEXT = '"' + "}\n" + TOOL_CALL_CLOSE
#: The tail *behind* the name: the closing quote of the name, the closing
#: brace of the arguments and the closing marker.
TAIL_BODY = TAIL_TEXT

#: Characters a tool name may consist of (the advertised names are the
#: reference; this is only the pre-filter for the vocabulary scan).
_NAME_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_")


def _arguments_close(body: str) -> Optional[int]:
    """Index (in ``body``) after the argument object is closed, or ``None``.

    The argument object is opened by the *forced prefix* (``{"arguments": {``),
    so the depth starts at one; the object is closed when the depth returns to
    zero.  Nested objects are counted, so a ``}`` inside a nested value does
    not end the envelope.

    The counter is **string aware**: a ``}`` inside a quoted value is part of
    the value and does not close anything.  Without that, a value such as
    ``"note": "a}b"`` would close the argument object early and the state
    machine would leave the legal path.
    """
    depth = 1
    in_string = False
    escaped = False
    for index, ch in enumerate(body):
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return index + 1
    return None


_WHITESPACE = " \t\r\n"


def _name_field_viable(text: str) -> bool:
    """Can ``text`` still become a legal name field?

    The legal name field is ``, "name": "<tool>"`` with free whitespace.  A
    text is viable iff it is a prefix of such a field:

    1. optional whitespace, then the **mandatory** comma,
    2. the key: a quote followed by a prefix of ``name``; the key may only be
       closed (with a second quote) when it is **complete**,
    3. optional whitespace, the colon, optional whitespace, the opening quote
       of the value - and then anything (the value is the tool name, which is
       constrained separately).

    The difference to the former regex is step 2: a truncated key (``"n``)
    may not be followed by the colon, because that would lock the name to a
    value that is not a tool name and that no token can repair.
    """
    index = 0
    size = len(text)
    while index < size and text[index] in _WHITESPACE:
        index += 1
    if index >= size:
        return True                       # nothing written yet
    if text[index] != ",":
        return False                      # the comma is mandatory
    index += 1
    while index < size and text[index] in _WHITESPACE:
        index += 1
    if index >= size:
        return True                       # the key has not started yet
    if text[index] != '"':
        return False
    index += 1
    end = index
    while end < size and text[end] != '"' and text[end] not in _WHITESPACE:
        end += 1
    partial = text[index:end]
    if not "name".startswith(partial):
        return False                      # the key is not a prefix of "name"
    if end >= size:
        # the key is still open: it may still be completed
        return True
    if text[end] != '"':
        # a partial key followed by something else cannot become "name"
        return False
    if partial != "name":
        return False                      # a closed key must be complete
    index = end + 1
    while index < size and text[index] in _WHITESPACE:
        index += 1
    if index >= size:
        return True
    if text[index] != ":":
        return False
    index += 1
    while index < size and text[index] in _WHITESPACE:
        index += 1
    if index >= size:
        return True
    if text[index] != '"':
        return False
    return True                           # the value may be anything


def _vocab_texts(tokenizer) -> Dict[int, str]:
    """``{token id: token text}`` for the whole vocabulary (cached per tokenizer).

    The cache is keyed by the tokenizer object, so a measurement run that
    creates one processor per cell does not rebuild the table 3,000 times.
    """
    cache = getattr(tokenizer, "_p8_vocab_texts", None)
    if cache is not None:
        return cache
    vocab = tokenizer.get_vocab()
    inverse = {}
    for token, idx in vocab.items():
        inverse[int(idx)] = token
    # The *added* special tokens (e.g. the eos of a chat template) live above
    # ``len(tokenizer)``; they are not part of the scorable vocabulary and
    # would index the score tensor out of range.
    limit = len(tokenizer)
    inverse = {idx: tok for idx, tok in inverse.items() if idx < limit}
    try:
        text_of = tokenizer.convert_tokens_to_string
    except Exception:  # pragma: no cover - every HF tokenizer has it
        text_of = None
    out = {}
    for idx, token in inverse.items():
        if text_of is not None:
            try:
                out[idx] = text_of([token])
                continue
            except Exception:  # noqa: BLE001 - fall back to the raw token
                pass
        out[idx] = token
    try:
        tokenizer._p8_vocab_texts = out
    except Exception:  # pragma: no cover - some tokenizers forbid attributes
        pass
    return out


class ToolCallLogitsProcessor:
    """Mask the decoder so that the tool-call protocol cannot be broken.

    Parameters
    ----------
    tokenizer
        The tokenizer of the measured model (used for the vocabulary and for
        the end-of-sequence token).
    tool_names
        The tool names of the **prompt** - never the gold answer of an item.
    max_tokens
        Hard cap: after that many generated tokens the envelope is closed.
    """

    def __init__(self, tokenizer, tool_names: Sequence[str], *,
                 max_tokens: int = 64, forbid_extra: bool = True):
        self.tokenizer = tokenizer
        self.tool_names = list(tool_names)
        self.max_tokens = int(max_tokens)
        self.forbid_extra = bool(forbid_extra)
        self._prompt_len: Optional[int] = None
        self._text = ""
        self._state = "prefix"
        self._name_prefix = ""
        self._vocab = _vocab_texts(tokenizer)
        self._name_tokens = self._collect_name_tokens()
        self._name_field_vocab = self._collect_name_field_tokens()
        self._prefix_ids = self._tokens_for(PREFIX_TEXT)
        self._name_field_ids = self._tokens_for(NAME_FIELD_RE.pattern)
        self._tail_ids = self._tokens_for(TAIL_TEXT)
        self._prefix_cache = {}

    # -- public helpers -----------------------------------------------------
    def reset(self) -> None:
        """Forget the recorded prompt length (before a new generation)."""
        self._prompt_len = None
        self._text = ""
        self._state = "prefix"
        self._name_prefix = ""

    @property
    def prompt_len(self) -> Optional[int]:
        return self._prompt_len

    @property
    def assistant_text(self) -> str:
        return self._text

    @property
    def state(self) -> str:
        return self._state

    # -- the processor ------------------------------------------------------
    def __call__(self, input_ids, scores):
        """Mask the illegal tokens of ``scores`` (same shape in, same out)."""
        ids = self._generated_ids(input_ids)
        self._text = self._decode(ids)
        self._advance_state()
        if self._state == "end" and self.forbid_extra:
            # the envelope is closed: no further text is allowed
            return self._force_eos(scores)
        if self._state == "broken":
            # the model left the legal path: the generation ends here and the
            # frozen parser scores the text (the failure shows up honestly in
            # the S endpoint instead of aborting the measurement)
            return self._force_eos(scores)
        if len(ids) >= self.max_tokens:
            # hard cap: the envelope is closed (possibly incomplete - the
            # parse rate of the arm is then reported honestly as the S
            # endpoint)
            return self._force_eos(scores)
        allowed = self._allowed_ids()
        if not allowed:
            if self._state == "prefix":
                # a configuration error: the tokenizer cannot express the
                # forced envelope at all.  This one *does* abort the cell.
                raise ValueError(
                    "constrained decoding: no token of the vocabulary continues "
                    f"the tool-call protocol (state={self._state!r}, text="
                    f"{self._text[-120:]!r})")
            # the model reached a state from which no token continues the
            # protocol: the generation ends here and the frozen parser
            # scores the text (the failure shows up in the S endpoint, not
            # as an infrastructure error)
            self._state = "broken"
            return self._force_eos(scores)
        return self._mask(scores, allowed)

    # -- internals ----------------------------------------------------------
    def _generated_ids(self, input_ids) -> List[int]:
        if self._prompt_len is None:
            self._prompt_len = int(input_ids.shape[-1])
        start = self._prompt_len
        try:
            row = input_ids[0]
        except Exception:  # noqa: BLE001 - never abort a generation
            return []
        if hasattr(row, "tolist"):
            try:
                return [int(i) for i in row[start:].tolist()]
            except Exception:  # noqa: BLE001
                return []
        try:
            return [int(i) for i in row[start:]]
        except Exception:  # noqa: BLE001
            return []

    def _decode(self, ids) -> str:
        """Decode the generated ids into text.

        ``skip_special_tokens`` stays **False**: the tool-call marker is an
        *added special token* in the Hermes tokenizer (id 128002), and
        dropping it would erase the envelope the state machine tracks.
        """
        if not ids:
            return ""
        try:
            return self.tokenizer.decode(ids, skip_special_tokens=False)
        except Exception:  # noqa: BLE001
            pass
        try:
            return self.tokenizer.decode(ids)
        except Exception:  # noqa: BLE001
            return ""

    def _tokens_for(self, text: str) -> List[int]:
        """The token ids of a forced text (as the tokenizer encodes it)."""
        try:
            return [int(i) for i in
                    self.tokenizer(text, add_special_tokens=False)["input_ids"]]
        except Exception:  # noqa: BLE001
            return []

    def _collect_name_tokens(self) -> List[int]:
        """Vocabulary entries that may take part in a tool name."""
        out = []
        for idx, text in self._vocab.items():
            if text and all(ch in _NAME_CHARS for ch in text):
                out.append(idx)
        return out

    def _collect_name_field_tokens(self) -> List[int]:
        """Vocabulary entries that may occur inside the forced name field."""
        out = []
        for idx, text in self._vocab.items():
            if text and all(ch in NAME_FIELD_CHARS for ch in text):
                out.append(idx)
        return out

    def _advance_state(self) -> None:
        """Derive the state from the generated text.

        The state is a pure function of the text (never of a step counter),
        so a resumed or replayed generation lands in the same state.

        A model that leaves the legal path does **not** raise: the state
        becomes ``broken`` and the generation ends (EOS).  The frozen parser
        then scores the text, so the failure is reported as a parse failure
        of the arm and not as an infrastructure error.
        """
        text = self._text
        if len(text) < len(PREFIX_TEXT):
            if not PREFIX_TEXT.startswith(text):
                self._state = "broken"
                return
            self._state = "prefix"
            return
        body = text[len(PREFIX_TEXT):]
        close_at = _arguments_close(body)
        if close_at is None:
            self._state = "free"
            return
        after = body[close_at:]
        match = NAME_FIELD_RE.match(after)
        if match is None:
            # the name field is still being written (the model may use any
            # spacing); it must stay on the path to the legal field
            if not _name_field_viable(after):
                self._state = "broken"
                return
            self._state = "name_field"
            return
        rest = after[match.end():]
        # the name ends at the first quote or closing brace
        end = len(rest)
        for position, ch in enumerate(rest):
            if ch in '"}':
                end = position
                break
        real_name, tail_part = rest[:end], rest[end:]
        if not any(name == real_name for name in self.tool_names):
            if any(name.startswith(real_name) for name in self.tool_names):
                self._state = "name"
                self._name_prefix = real_name
                return
            self._state = "broken"
            return
        if tail_part.startswith(TAIL_BODY):
            # the envelope is closed; the model may keep talking afterwards
            self._state = "end"
        elif TAIL_BODY.startswith(tail_part):
            self._state = "tail"
        else:
            self._state = "broken"

    def _allowed_ids(self) -> set:
        """The token ids that may follow the current state."""
        if self._state == "prefix":
            return self._tokens_extending(PREFIX_TEXT, self._text)
        if self._state == "free":
            return set(self._vocab)      # the model writes the arguments
        if self._state == "name_field":
            return self._name_field_tokens()
        if self._state == "name":
            return self._name_candidates()
        if self._state == "tail":
            return self._tokens_extending(TAIL_BODY, self._tail_done(), allow_overshoot=True)
        if self._state == "end":
            # ``forbid_extra=False``: the model may keep talking after the
            # closed envelope (the mask does not restrict it any more)
            return set(self._vocab)
        return set()                     # "broken": the generation ends

    def _after_arguments(self) -> str:
        """The generated text behind the closed argument object."""
        body = self._text[len(PREFIX_TEXT):]
        close_at = _arguments_close(body)
        return body[close_at:] if close_at else ""

    def _tail_done(self) -> str:
        """The part of the forced tail that is already emitted."""
        after = self._after_arguments()
        match = NAME_FIELD_RE.match(after)
        if match is None:
            return ""
        rest = after[match.end():]
        end = len(rest)
        for position, ch in enumerate(rest):
            if ch in '"}':
                end = position
                break
        return rest[end:]

    def _name_field_tokens(self) -> set:
        """Tokens that keep the forced name field reachable.

        A token is allowed when the text so far **plus** the token is still a
        prefix of a legal name field (``_name_field_viable``).
        """
        after = self._after_arguments()
        out = set()
        for idx in self._name_field_vocab:
            text = self._vocab[idx]
            if not text:
                continue
            if _name_field_viable(after + text):
                out.add(idx)
        return out

    def _tokens_extending(self, target: str, done: str,
                          allow_overshoot: bool = False) -> set:
        """Tokens whose text continues ``target`` after ``done``.

        The check is on the **concatenation**: a BPE tokenizer splits the
        target at its own boundaries, so "the token text is a prefix of the
        remainder" is the wrong condition (it dead-ends on every boundary
        mismatch).  A token is allowed when ``done + token`` is still a prefix
        of the target; with ``allow_overshoot`` a token may also cover the
        rest of the target completely (the closing marker).

        The candidate set is pre-filtered per target (the targets are fixed
        strings), so the per-step cost stays small even with a 128k
        vocabulary.
        """
        candidates = self._prefix_cache.get(target)
        if candidates is None:
            candidates = set()
            for idx, text in self._vocab.items():
                # a candidate is any token whose text occurs in the target
                # (the per-step check decides whether it fits *here*)
                if text and text in target:
                    candidates.add(idx)
            self._prefix_cache[target] = candidates
        out = set()
        for idx in candidates:
            combined = done + self._vocab[idx]
            if target.startswith(combined):
                out.add(idx)
            elif allow_overshoot and combined.startswith(target):
                out.add(idx)
        return out

    def _name_candidates(self) -> set:
        """Tokens that keep the name inside the advertised tool names.

        A token that starts the closing quote is allowed as soon as the typed
        name is an **exact** advertised tool - the quote belongs to the tail.
        """
        out = set()
        prefix = self._name_prefix
        exact = any(name == prefix for name in self.tool_names)
        for idx in self._name_tokens:
            text = self._vocab[idx]
            if not text:
                continue
            candidate = prefix + text
            if any(name.startswith(candidate) for name in self.tool_names):
                out.add(idx)
        if exact:
            for idx, text in self._vocab.items():
                if text.startswith('"'):
                    out.add(idx)
        return out

    def _mask(self, scores, allowed):
        """Set every disallowed token to -inf (torch in, torch out)."""
        try:
            import torch
        except Exception:  # pragma: no cover - torch is a project dependency
            return scores
        masked = scores.clone()
        width = int(masked.shape[-1])
        keep = torch.tensor(sorted(i for i in allowed if 0 <= i < width),
                            dtype=torch.long, device=masked.device)
        if keep.numel() == 0:
            masked.fill_(float("-inf"))
            return masked
        masked.fill_(float("-inf"))
        masked[..., keep] = scores[..., keep]
        return masked

    def _force_eos(self, scores):
        eos = getattr(self.tokenizer, "eos_token_id", None)
        if eos is None:
            raise ValueError("constrained decoding: the tokenizer exposes no "
                             "eos_token_id, so the envelope cannot be closed")
        allowed = ({int(e) for e in eos} if isinstance(eos, (list, tuple, set))
                   else {int(eos)})
        return self._mask(scores, allowed)


def build_tool_call_processor(tokenizer, tool_names: Sequence[str], *,
                              max_tokens: int = 64,
                              forbid_extra: bool = True) -> ToolCallLogitsProcessor:
    """Build a :class:`ToolCallLogitsProcessor` for the given tool names.

    ``tool_names`` must be the tool names that the **prompt** advertises (the
    ``<tools>`` block) - never the gold answer of an item.
    """
    return ToolCallLogitsProcessor(tokenizer, tool_names,
                                   max_tokens=max_tokens,
                                   forbid_extra=forbid_extra)
