"""Sample text from a trained MiniLLM checkpoint.

Usage:
    .venv/bin/python generate.py --prompt "Xin chào" --max-new-tokens 120
    .venv/bin/python generate.py --checkpoint checkpoints/latest.pt --temperature 0.8 --top-k 40
    .venv/bin/python generate.py --prompt "Xin chào" --frequency-penalty 1.5 --presence-penalty 0.5
    .venv/bin/python generate.py --chat --prompt "Xin chào" --system "Bạn là trợ lý"  # SFT chat mode
"""

import argparse

import torch
from tokenizers import Tokenizer

from sft_data import render_chat_prompt
from train import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--tokenizer", default="tokenizer_model/tokenizer.json")
    parser.add_argument("--prompt", default="Xin chào")
    parser.add_argument(
        "--chat",
        action="store_true",
        help="render the prompt through the SFT chat template (use with an SFT checkpoint)",
    )
    parser.add_argument(
        "--system",
        default=None,
        help="optional system message for --chat (requires --chat)",
    )
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--frequency-penalty",
        type=float,
        default=0.0,
        help="subtract penalty x count from the logits of tokens generated so far "
        "(anti-repetition; 0 = off, negative = encourage repetition)",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=0.0,
        help="subtract penalty from the logits of tokens generated at least once "
        "(anti-repetition; 0 = off, negative = encourage repetition)",
    )
    parser.add_argument("--device", default=None, help="e.g. cuda / cpu (default: cuda if available)")
    args = parser.parse_args()

    if args.system is not None and not args.chat:
        parser.error("--system requires --chat")

    if args.max_new_tokens <= 0:
        # A non-positive value would silently return the prompt unchanged
        # (range(-5) is empty), which reads as a broken model
        parser.error("--max-new-tokens must be > 0")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = load_checkpoint(args.checkpoint, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)

    if args.chat:
        messages = []
        if args.system:
            messages.append({"role": "system", "content": args.system})
        messages.append({"role": "user", "content": args.prompt})
        prompt_text = render_chat_prompt(messages)
    else:
        prompt_text = args.prompt

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False).ids
    assert prompt_ids, "empty prompt — nothing to encode"
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tokenizer.token_to_id("<|eos|>"),
        frequency_penalty=args.frequency_penalty,
        presence_penalty=args.presence_penalty,
    )

    continuation = tokenizer.decode(out_ids[0, len(prompt_ids) :].tolist())
    if args.chat:
        # Chat mode: print only what the model generated, not the rendered template
        print(continuation)
    else:
        print(args.prompt + continuation)


if __name__ == "__main__":
    main()
