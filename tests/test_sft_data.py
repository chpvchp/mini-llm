"""Regression tests for sft_data.py (issue #21).

Guards the chat-template rendering, the loss mask (only assistant content, the
<|end|> closing an assistant turn, and the final <|eos|> are trained), the
JSONL/JSON-array loading, padding, and the batching contract.
"""

import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer

from sft_data import (
    ASSISTANT,
    BOS,
    END,
    EOS,
    PAD,
    SYSTEM,
    USER,
    get_sft_batch,
    load_sft_dataset,
    render_chat,
    render_chat_prompt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TOKENIZER_PATH = REPO_ROOT / "tokenizer_model" / "tokenizer.json"


@pytest.fixture(scope="module")
def tokenizer():
    return Tokenizer.from_file(str(TOKENIZER_PATH))


def _write_jsonl(tmp_path, samples, name="sft.jsonl"):
    """Write samples (list of messages-lists) as a JSONL file; return the path."""
    path = tmp_path / name
    path.write_text(
        "".join(json.dumps({"messages": m}) + "\n" for m in samples),
        encoding="utf-8",
    )
    return path


# ---------------------------------------------------------------------------
# render_chat
# ---------------------------------------------------------------------------


class TestRenderChat:
    def test_single_turn(self):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        assert render_chat(messages) == (
            f"{BOS}{USER}hi{END}{ASSISTANT}hello{END}{EOS}"
        )

    def test_multi_turn_with_system(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
            {"role": "assistant", "content": "a2"},
        ]
        assert render_chat(messages) == (
            f"{BOS}{SYSTEM}sys{END}{USER}u1{END}{ASSISTANT}a1{END}"
            f"{USER}u2{END}{ASSISTANT}a2{END}{EOS}"
        )

    def test_no_separator_between_turns(self):
        # Turns are concatenated with no newline — the special tokens are the
        # separators (see sft_data module docstring for why).
        messages = [
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
        ]
        text = render_chat(messages)
        assert "\n" not in text


class TestRenderChatValidation:
    def test_empty_messages_raises(self):
        with pytest.raises(ValueError, match="non-empty list"):
            render_chat([])

    def test_last_must_be_assistant(self):
        with pytest.raises(ValueError, match="assistant"):
            render_chat([{"role": "user", "content": "hi"}])

    def test_invalid_role_raises(self):
        with pytest.raises(ValueError, match="invalid role"):
            render_chat([
                {"role": "user", "content": "hi"},
                {"role": "tool", "content": "x"},
                {"role": "assistant", "content": "yo"},
            ])

    def test_empty_content_raises(self):
        with pytest.raises(ValueError, match="non-empty string"):
            render_chat([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": ""},
            ])

    def test_special_token_in_content_raises(self):
        with pytest.raises(ValueError, match="special token"):
            render_chat([
                {"role": "user", "content": f"what is {USER}?"},
                {"role": "assistant", "content": "ok"},
            ])

    def test_message_not_dict_raises(self):
        with pytest.raises(ValueError, match="must be a dict"):
            render_chat(["not a dict", {"role": "assistant", "content": "x"}])


# ---------------------------------------------------------------------------
# render_chat_prompt (generate.py --chat)
# ---------------------------------------------------------------------------


class TestRenderChatPrompt:
    def test_single_user_turn_ends_at_assistant(self):
        messages = [{"role": "user", "content": "hi"}]
        assert render_chat_prompt(messages) == f"{BOS}{USER}hi{END}{ASSISTANT}"

    def test_no_eos_appended(self):
        # Unlike render_chat, the prompt must NOT end with <|eos|> — the model
        # continues from the assistant role token.
        messages = [{"role": "user", "content": "hi"}]
        assert not render_chat_prompt(messages).endswith(EOS)

    def test_multi_turn_history_with_system(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u1"},
            {"role": "assistant", "content": "a1"},
            {"role": "user", "content": "u2"},
        ]
        assert render_chat_prompt(messages) == (
            f"{BOS}{SYSTEM}sys{END}{USER}u1{END}{ASSISTANT}a1{END}"
            f"{USER}u2{END}{ASSISTANT}"
        )

    def test_last_must_be_user(self):
        with pytest.raises(ValueError, match="user"):
            render_chat_prompt([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
            ])

    def test_empty_messages_raises(self):
        with pytest.raises(ValueError, match="non-empty list"):
            render_chat_prompt([])

    def test_special_token_in_content_raises(self):
        with pytest.raises(ValueError, match="special token"):
            render_chat_prompt([{"role": "user", "content": f"what is {USER}?"}])


# ---------------------------------------------------------------------------
# load_sft_dataset
# ---------------------------------------------------------------------------


class TestLoadSftDataset:
    def test_shapes_dtypes_and_padding(self, tokenizer, tmp_path):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        path = _write_jsonl(tmp_path, [messages])
        block_size = 64
        inputs, labels, stats = load_sft_dataset(path, tokenizer, block_size)

        assert inputs.shape == (1, block_size)
        assert labels.shape == (1, block_size)
        assert inputs.dtype == torch.int32
        assert labels.dtype == torch.int32

        # Real region = ids[:-1]; the rest is <|pad|> input / -100 label.
        ids = tokenizer.encode(render_chat(messages), add_special_tokens=False).ids
        n_real = len(ids) - 1
        # Single kept sample: mean real tokens == its real length
        assert stats == {"total": 1, "kept": 1, "skipped_long": 0, "mean_tokens": n_real}
        pad_id = tokenizer.token_to_id(PAD)
        assert inputs[0, :n_real].tolist() == ids[:-1]
        assert (inputs[0, n_real:] == pad_id).all()
        assert (labels[0, n_real:] == -100).all()

    def test_jsonl_and_json_array_agree(self, tokenizer, tmp_path):
        messages = [
            {"role": "user", "content": "alpha"},
            {"role": "assistant", "content": "beta"},
        ]
        jsonl = _write_jsonl(tmp_path, [messages], name="a.jsonl")
        arr = tmp_path / "b.json"
        arr.write_text(json.dumps([{"messages": messages}]), encoding="utf-8")

        in_a, lab_a, _ = load_sft_dataset(jsonl, tokenizer, 64)
        in_b, lab_b, _ = load_sft_dataset(arr, tokenizer, 64)
        assert torch.equal(in_a, in_b)
        assert torch.equal(lab_a, lab_b)

    def test_bare_list_samples_accepted(self, tokenizer, tmp_path):
        # A JSON array of bare message lists (no {"messages": ...} wrapper).
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "yo"},
        ]
        arr = tmp_path / "bare.json"
        arr.write_text(json.dumps([messages]), encoding="utf-8")
        inputs, labels, stats = load_sft_dataset(arr, tokenizer, 64)
        assert stats["kept"] == 1

    def test_loss_mask_covers_only_assistant(self, tokenizer, tmp_path):
        messages = [
            {"role": "system", "content": "sysmsg"},
            {"role": "user", "content": "usermsg"},
            {"role": "assistant", "content": "asstmsg"},
            {"role": "user", "content": "usermsg2"},
            {"role": "assistant", "content": "asstmsg2"},
        ]
        path = _write_jsonl(tmp_path, [messages])
        inputs, labels, _ = load_sft_dataset(path, tokenizer, 128)

        ids = tokenizer.encode(render_chat(messages), add_special_tokens=False).ids
        n_real = len(ids) - 1
        real_labels = labels[0, :n_real].tolist()

        # Independently mark trainable target positions in `ids`: assistant
        # content, the <|end|> closing an assistant turn, and the final <|eos|>.
        assistant_id = tokenizer.token_to_id(ASSISTANT)
        end_id = tokenizer.token_to_id(END)
        trainable = [False] * len(ids)
        in_asst = False
        for j, tok in enumerate(ids):
            if tok == assistant_id:
                in_asst = True
            elif in_asst:
                trainable[j] = True
                if tok == end_id:
                    in_asst = False
        trainable[-1] = True  # final <|eos|>

        # Label i predicts ids[i+1]; it is trained iff ids[i+1] is trainable.
        for i in range(n_real):
            if trainable[i + 1]:
                assert real_labels[i] == ids[i + 1]
            else:
                assert real_labels[i] == -100

    def test_last_label_is_eos(self, tokenizer, tmp_path):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        path = _write_jsonl(tmp_path, [messages])
        _, labels, _ = load_sft_dataset(path, tokenizer, 64)
        ids = tokenizer.encode(render_chat(messages), add_special_tokens=False).ids
        eos_id = tokenizer.token_to_id(EOS)
        # The last real label (position len(ids)-2) predicts the final <|eos|>.
        assert labels[0, len(ids) - 2].item() == eos_id

    def test_user_turn_is_masked(self, tokenizer, tmp_path):
        messages = [
            {"role": "user", "content": "usermsg"},
            {"role": "assistant", "content": "asstmsg"},
        ]
        path = _write_jsonl(tmp_path, [messages])
        _, labels, _ = load_sft_dataset(path, tokenizer, 128)

        ids = tokenizer.encode(render_chat(messages), add_special_tokens=False).ids
        user_id = tokenizer.token_to_id(USER)
        end_id = tokenizer.token_to_id(END)
        # Locate the first user turn [user_id ... end_id]; every label it
        # produces (user content and the user's <|end|>) must be masked.
        start = ids.index(user_id)
        end = ids.index(end_id, start)
        for i in range(start, end):  # label i predicts ids[i+1], all user-side
            assert labels[0, i].item() == -100

    def test_long_samples_skipped(self, tokenizer, tmp_path):
        short = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        long = [
            {"role": "user", "content": "word " * 500},
            {"role": "assistant", "content": "hello"},
        ]
        path = _write_jsonl(tmp_path, [short, long])
        inputs, labels, stats = load_sft_dataset(path, tokenizer, 64)
        assert stats["total"] == 2
        assert stats["kept"] == 1
        assert stats["skipped_long"] == 1
        assert inputs.shape == (1, 64)

    def test_all_too_long_raises(self, tokenizer, tmp_path):
        long = [
            {"role": "user", "content": "word " * 500},
            {"role": "assistant", "content": "hello"},
        ]
        path = _write_jsonl(tmp_path, [long])
        with pytest.raises(ValueError, match="no usable samples"):
            load_sft_dataset(path, tokenizer, 64)

    def test_missing_chat_token_raises(self, tmp_path):
        # A tokenizer without the chat tokens must fail loudly.
        from tokenizers import Tokenizer as T
        from tokenizers.models import BPE

        bare = T(BPE(unk_token="<unk>"))
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        path = _write_jsonl(tmp_path, [messages])
        with pytest.raises(ValueError, match="missing the special token"):
            load_sft_dataset(path, bare, 64)


# ---------------------------------------------------------------------------
# get_sft_batch
# ---------------------------------------------------------------------------


class TestGetSftBatch:
    def test_shape_and_dtype(self, tokenizer, tmp_path, cpu_device):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        path = _write_jsonl(tmp_path, [messages, messages, messages])
        inputs, labels, _ = load_sft_dataset(path, tokenizer, 32)
        x, y = get_sft_batch(inputs, labels, batch_size=2, device=cpu_device)
        assert x.shape == (2, 32)
        assert y.shape == (2, 32)
        assert x.dtype == torch.long  # cross_entropy requires Long targets
        assert y.dtype == torch.long

    def test_reproducible_with_generator(self, tokenizer, tmp_path, cpu_device):
        messages = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
        ]
        path = _write_jsonl(tmp_path, [messages, messages, messages])
        inputs, labels, _ = load_sft_dataset(path, tokenizer, 32)
        gen_a = torch.Generator().manual_seed(7)
        gen_b = torch.Generator().manual_seed(7)
        x1, y1 = get_sft_batch(inputs, labels, 2, cpu_device, generator=gen_a)
        x2, y2 = get_sft_batch(inputs, labels, 2, cpu_device, generator=gen_b)
        assert torch.equal(x1, x2)
        assert torch.equal(y1, y2)


# ---------------------------------------------------------------------------
# Roundtrip
# ---------------------------------------------------------------------------


class TestRoundtrip:
    def test_content_survives_encode_decode(self, tokenizer):
        messages = [
            {"role": "user", "content": "Xin chào thế giới"},
            {"role": "assistant", "content": "Tôi có thể giúp gì cho bạn?"},
        ]
        ids = tokenizer.encode(render_chat(messages), add_special_tokens=False).ids
        decoded = tokenizer.decode(ids)
        # Special tokens decode to empty; the content must survive intact.
        assert "Xin chào thế giới" in decoded
        assert "Tôi có thể giúp gì cho bạn?" in decoded