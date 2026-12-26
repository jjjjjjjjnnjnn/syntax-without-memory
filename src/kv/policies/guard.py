"""Structure/name guard policies (P5 / Track B). Stdlib-only by design.

Idea provenance (thought only, no upstream code): the CFG-anchor protection of
the frozen Track-A defence (``src/defense/masker.py``) re-realised for the
**real** KV-cache setting.

Why a character set is not enough (P5_SPEC 4.4, verified against a real BPE
vocabulary): ``{"``, ``":``, ``},`` are single tokens and function names span
subwords -- so the protected set must be derived from the vocabulary the model
actually uses.

Two policies, deliberately kept apart (P5_SPEC 4.4 / hypothesis H3'):

* ``guard-struct``       -- structural tokens only (no function names): tests
                            whether keeping *syntax* alive is enough;
* ``guard-struct+names`` -- plus the subword ids of the **static tool schema**
                            names (B1: never from the gold instance/instruction
                            text).

**Oracle isolation (P5B_SPEC 16.1, mandatory)**: :func:`name_token_ids` consumes
*encodings of the static tool names only*. Nothing in this module may see an
instruction text, a gold answer or a distractor list.

Realisation note (P5B_SPEC 2): both guard policies are *sink + protected
positions* -- the eviction algorithm is unchanged, only the inviolable set grows.
That is exactly what ``sink.select_keep_indices(protected=...)`` was built for.
"""

__all__ = ["P5_STRUCT_CHARS", "P5_PUNCT_CHARS", "derive_struct_token_ids",
           "derive_punct_token_ids", "name_token_ids",
           "greedy_subword_ids", "protected_positions", "guard_protected"]

# Track A uses frozenset('{}[],:"\'()') for its CFG masker; P5 adds '_' because
# in BPE tool-call output the underscore inside a function name is structural
# glue (``read_lab_thermometer``). Documented deviation, not an accident.
P5_STRUCT_CHARS = frozenset("{}[],:\"'()_")

# ``guard-punct`` (Amendment A7-4 / T2): the *SepLLM* reading of "structural" —
# separators/punctuation only (its set is ``. , ? ! ; :`` plus whitespace; see
# audit/P5_TECH_SURVEY_20261019.md §3.5). Deliberately **narrower** than
# P5_STRUCT_CHARS: no braces, no quotes, no underscore. The contrast between the
# two protected sets is the experiment.
P5_PUNCT_CHARS = frozenset(".,?!;:")
P5_WHITESPACE_CHARS = frozenset(" \t\n\r")


def derive_struct_token_ids(vocab, marker="Ġ", extra_chars=()):
    """Token ids whose (marker-stripped) text consists only of structure chars.

    ``vocab`` maps a vocabulary entry to its id (``tokenizer.get_vocab()``).
    ``marker`` is the byte-level space marker of the tokenizer (``"Ġ"`` for the
    Llama-3 BPE); a leading marker is stripped before testing, so ``" { "`` and
    ``"{"`` both qualify. Tokens that are a bare marker (pure whitespace) count
    as structural too -- whitespace between tokens is glue.
    """
    chars = set(P5_STRUCT_CHARS) | set(extra_chars)
    out = set()
    for token, idx in vocab.items():
        text = token[len(marker):] if marker and token.startswith(marker) else token
        if text and all(c in chars for c in text):
            out.add(int(idx))
        elif not text and token:  # bare marker == whitespace glue
            out.add(int(idx))
    return frozenset(out)


def derive_punct_token_ids(vocab, marker="Ġ"):
    """Token ids that are pure punctuation/whitespace (``guard-punct``, A7-4/T2).

    Much narrower than :func:`derive_struct_token_ids`: only ``. , ? ! ; :`` and
    whitespace count (the SepLLM separator set), so braces, quotes and the
    underscore are **not** protected. Deterministic, vocabulary-derived, and
    independent of any prompt instance.
    """
    chars = set(P5_PUNCT_CHARS) | set(P5_WHITESPACE_CHARS)
    out = set()
    for token, idx in vocab.items():
        text = token[len(marker):] if marker and token.startswith(marker) else token
        if text and all(c in chars for c in text):
            out.add(int(idx))
        elif not text and token:  # bare marker == whitespace glue
            out.add(int(idx))
    return frozenset(out)


def name_token_ids(encodings):
    """Union of token ids from encodings of **static schema names** (B1).

    ``encodings`` is an iterable of token-id sequences, e.g.
    ``[tokenizer(f"{name}")["input_ids"] for name in schema_names]``. Callers
    must build it from the frozen tool schema, never from instruction text.
    """
    out = set()
    for ids in encodings:
        out.update(int(i) for i in ids)
    return frozenset(out)


def greedy_subword_ids(vocab, text, marker="Ġ"):
    """Longest-match approximate subwords for ``text`` (offline fallback).

    This is *not* the tokenizer's own merge order -- it exists so that the guard
    logic can be unit-tested and sanity-checked without loading a tokenizer.
    Whenever a real tokenizer is available, use :func:`name_token_ids` with its
    encodings instead (P5B_SPEC 16.1); using this fallback for measurement would
    silently mis-derive the protected set, so the harness records which one ran.
    """
    ids, i, n = [], 0, len(text)
    while i < n:
        best = None
        for j in range(n, i, -1):
            piece = text[i:j]
            for cand in (piece, marker + piece):
                if cand in vocab:
                    best = (j, int(vocab[cand]))
                    break
            if best:
                break
        if best is None:  # unknown piece: skip one char (caller must log this)
            i += 1
            continue
        i, idx = best
        ids.append(idx)
    return tuple(ids)


def protected_positions(prompt_ids, struct_ids=(), name_ids=()):
    """Physical positions of the prompt whose token id is guarded (ascending).

    ``prompt_ids`` are the ids fed to the model; the returned positions index
    into that list, which is what ``sink.select_keep_indices(protected=...)``
    expects for a prefill-time eviction.
    """
    keep = set(struct_ids) | set(name_ids)
    if not keep:
        return ()
    return tuple(i for i, t in enumerate(prompt_ids) if int(t) in keep)


def guard_protected(policy, prompt_ids, vocab, name_encodings=(), marker="Ġ"):
    """Protected positions for a guard policy codename (harness entry point).

    ``policy`` in {``guard-struct``, ``guard-struct+names``}. ``vocab`` is the
    tokenizer vocabulary mapping; ``name_encodings`` are the **static schema**
    name encodings (required for the ``+names`` variant, ignored otherwise).
    """
    struct_ids = derive_struct_token_ids(vocab, marker=marker)
    if policy == "guard-struct":
        return protected_positions(prompt_ids, struct_ids=struct_ids)
    if policy == "guard-struct+names":
        return protected_positions(prompt_ids, struct_ids=struct_ids,
                                   name_ids=name_token_ids(name_encodings))
    raise ValueError(f"not a guard policy: {policy!r}")
