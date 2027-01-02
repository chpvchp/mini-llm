"""SFT data pipeline for ``train.py --train-type sft``.

Renders chat-completion ``messages`` lists into the repo's chat template,
loads JSONL / JSON-array datasets, and builds loss-masked batches.

Template (turns are concatenated with NO separator — the special tokens are
the separators themselves):

    <|bos|><|system|>{sys}<|end|><|user|>{u1}<|end|><|assistant|>{a1}<|end|><|eos|>

Why no newlines between turns: the token immediately after an assistant
``<|end|>`` is never a *trainable* target — mid-conversation it is the next
``<|user|``, which the model must not learn to emit — so a structural ``\\n``
there would only add masked noise. What matters is the end of the
conversation: with no separator, the final ``<|eos|>`` sits directly after the
last ``<|end|>``, giving the model a clean, direct "stop here" signal.

Loss masking: loss is computed only on assistant content, the ``<|end|>`` that
closes each assistant turn, and the final ``<|eos|>``. Every other position is
masked with ``-100``, which ``F.cross_entropy`` ignores by default — so no
``model.py`` change is needed.
"""

import json
from pathlib import Path

import torch

# Chat-template special tokens — must match tokenizer_model/tokenizer_llm.py.
BOS = "<|bos|>"
EOS = "<|eos|>"
SYSTEM = "<|system|>"
USER = "<|user|>"
ASSISTANT = "<|assistant|>"
END = "<|end|>"
PAD = "<|pad|>"
UNK = "<|unk|>"

_ROLE_TOKEN = {"system": SYSTEM, "user": USER, "assistant": ASSISTANT}
_VALID_ROLES = ("system", "user", "assistant")
# Special tokens that must not appear literally in message content: the
# tokenizer would split them out as whole units and break the turn structure.
_FORBIDDEN = (BOS, EOS, SYSTEM, USER, ASSISTANT, END, PAD, UNK)


def _validate_messages(messages: list[dict], last_role: str) -> None:
    """Shared validation for ``render_chat`` / ``render_chat_prompt``.

    Raises ``ValueError`` on any structure that would break the turn structure:
    non-list/empty messages, missing/invalid role, empty content, a special
    token embedded in content, or a last message that is not ``last_role``.
    """
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    for i, msg in enumerate(messages):
        if not isinstance(msg, dict):
            raise ValueError(f"message {i} must be a dict with 'role' and 'content'")
        role = msg.get("role")
        content = msg.get("content")
        if role not in _VALID_ROLES:
            raise ValueError(
                f"message {i}: invalid role {role!r}, expected one of {_VALID_ROLES}"
            )
        if not isinstance(content, str) or not content:
            raise ValueError(f"message {i}: 'content' must be a non-empty string")
        for tok in _FORBIDDEN:
            if tok in content:
                raise ValueError(
                    f"message {i}: 'content' must not contain the special token {tok!r}"
                )
    if messages[-1]["role"] != last_role:
        raise ValueError(f"the last message must have role {last_role!r}")


def render_chat(messages: list[dict]) -> str:
    """Render a chat-completion ``messages`` list into the template string.

    Raises ``ValueError`` on any structure that would break the turn structure
    or the loss mask: non-list/empty messages, missing/invalid role, empty
    content, a special token embedded in content, or a last message that is not
    ``assistant``.
    """
    _validate_messages(messages, "assistant")
    parts = [BOS]
    for msg in messages:
        parts.append(f"{_ROLE_TOKEN[msg['role']]}{msg['content']}{END}")
    parts.append(EOS)
    return "".join(parts)


def render_chat_prompt(messages: list[dict]) -> str:
    """Render a chat history into the template string, ending at the assistant
    role token — a prompt for the model to continue (used by ``generate.py --chat``).

    Unlike ``render_chat`` no ``<|eos|>`` is appended, and the last message must
    have role ``user`` (the prompt the model should answer). Raises ``ValueError``
    on the same invalid structures as ``render_chat``.
    """
    _validate_messages(messages, "user")
    parts = [BOS]
    for msg in messages:
        parts.append(f"{_ROLE_TOKEN[msg['role']]}{msg['content']}{END}")
    parts.append(ASSISTANT)
    return "".join(parts)


def _extract_messages(item) -> list[dict]:
    """Pull the messages list from a dataset item.

    Accepts the chat-completion shape ``{"messages": [...]}`` (the documented
    format) or a bare ``[...]`` list for convenience.
    """
    if isinstance(item, dict) and "messages" in item:
        return item["messages"]
    if isinstance(item, list):
        return item
    raise ValueError(
        "each sample must be an object with a 'messages' field "
        "(or a bare list of messages)"
    )


def _load_samples(path: str | Path) -> list[list[dict]]:
    """Read a JSONL file (one ``{"messages": [...]}`` per line) or a JSON array.

    The format is auto-detected: a file whose first non-whitespace character is
    ``[`` is parsed as a JSON array, otherwise as JSONL.
    """
    text = Path(path).read_text(encoding="utf-8")
    stripped = text.strip()
    if not stripped:
        raise ValueError(f"{path}: file is empty")

    if stripped[0] == "[":
        data = json.loads(stripped)
        if not isinstance(data, list):
            raise ValueError(f"{path}: JSON array expected a list at the top level")
        return [_extract_messages(item) for item in data]

    samples = []
    for lineno, line in enumerate(stripped.splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{path}:{lineno}: invalid JSON ({e})") from e
        samples.append(_extract_messages(item))
    if not samples:
        raise ValueError(f"{path}: no samples found")
    return samples


def _target_mask(ids: list[int], tokenizer) -> list[bool]:
    """Per-token flag: is this token a trainable *target*?

    True for assistant content, the ``<|end|>`` closing an assistant turn, and
    the final ``<|eos|>``. The caller shifts this by one to build labels.
    """
    assistant_id = tokenizer.token_to_id(ASSISTANT)
    end_id = tokenizer.token_to_id(END)
    eos_id = tokenizer.token_to_id(EOS)

    is_target = [False] * len(ids)
    in_assistant = False
    for j, tok in enumerate(ids):
        if tok == assistant_id:
            in_assistant = True  # the role token itself is input, not a target
        elif in_assistant:
            if tok == end_id:
                is_target[j] = True  # learn to close the reply with <|end|>
                in_assistant = False
            else:
                is_target[j] = True  # assistant content
    if ids and ids[-1] == eos_id:
        is_target[-1] = True  # learn to stop the conversation with <|eos|>
    return is_target


def load_sft_dataset(path: str | Path, tokenizer, block_size: int):
    """Tokenize an SFT dataset into padded, loss-masked tensors.

    Returns ``(inputs, labels, stats)`` where ``inputs`` and ``labels`` are
    ``int32`` tensors of shape ``(N, block_size)``. ``labels`` holds ``-100`` at
    every position that is not a trainable target (see ``_target_mask``).
    ``stats`` reports ``total``, ``kept``, and ``skipped_long`` counts, plus
    ``mean_tokens`` (mean real tokens per kept sample, padding excluded).

    Samples whose token sequence does not fit (``len(ids) > block_size + 1``,
    since the input is ``ids[:-1]``) are skipped and counted in ``stats``.
    """
    # The chat tokens must exist in the tokenizer, or the mask is meaningless.
    for tok in (BOS, EOS, SYSTEM, USER, ASSISTANT, END, PAD):
        if tokenizer.token_to_id(tok) is None:
            raise ValueError(
                f"tokenizer is missing the special token {tok!r} — retrain it "
                "with tokenizer_model/tokenizer_llm.py"
            )

    pad_id = tokenizer.token_to_id(PAD)
    samples = _load_samples(path)

    inputs_rows: list[list[int]] = []
    labels_rows: list[list[int]] = []
    total_real_tokens = 0
    skipped_long = 0

    for messages in samples:
        text = render_chat(messages)
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        if len(ids) > block_size + 1:
            skipped_long += 1
            continue

        is_target = _target_mask(ids, tokenizer)
        input_ids = ids[:-1]
        total_real_tokens += len(input_ids)
        labels = [
            t if is_target[i + 1] else -100 for i, t in enumerate(ids[1:])
        ]

        # Pad to block_size: inputs with <|pad|>, labels with -100.
        pad_len = block_size - len(input_ids)
        input_ids += [pad_id] * pad_len
        labels += [-100] * pad_len

        inputs_rows.append(input_ids)
        labels_rows.append(labels)

    if not inputs_rows:
        raise ValueError(
            f"{path}: no usable samples (all {skipped_long} were too long for "
            f"block_size={block_size})"
        )

    inputs = torch.tensor(inputs_rows, dtype=torch.int32)
    labels = torch.tensor(labels_rows, dtype=torch.int32)
    stats = {
        "total": len(samples),
        "kept": len(inputs_rows),
        "skipped_long": skipped_long,
        # Mean real (non-pad) tokens per kept sample — train.py uses it for the
        # SFT throughput metric so padding does not inflate tok_s.
        "mean_tokens": total_real_tokens / len(inputs_rows),
    }
    return inputs, labels, stats


def get_sft_batch(inputs, labels, batch_size: int, device, generator=None):
    """Sample a batch of random SFT rows; returns ``(x, y)`` as Long tensors.

    Mirrors ``train.get_batch``'s contract (Long targets for cross_entropy) but
    samples whole padded rows instead of contiguous slices of a flat stream.
    """
    ix = torch.randint(inputs.shape[0], (batch_size,), generator=generator)
    x = inputs[ix].long().to(device)
    y = labels[ix].long().to(device)
    return x, y