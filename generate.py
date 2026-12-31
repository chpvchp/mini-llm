"""Sample text from a trained MiniLLM checkpoint.

Usage:
    .venv/bin/python generate.py --prompt "Xin chào" --max-new-tokens 120
    .venv/bin/python generate.py --checkpoint checkpoints/latest.pt --temperature 0.8 --top-k 40
"""

import argparse

import torch
from tokenizers import Tokenizer

from train import load_checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="checkpoints/latest.pt")
    parser.add_argument("--tokenizer", default="tokenizer_model/tokenizer.json")
    parser.add_argument("--prompt", default="Xin chào")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--device", default=None, help="e.g. cuda / cpu (default: cuda if available)")
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, _ = load_checkpoint(args.checkpoint, device)
    tokenizer = Tokenizer.from_file(args.tokenizer)

    prompt_ids = tokenizer.encode(args.prompt, add_special_tokens=False).ids
    assert prompt_ids, "empty prompt — nothing to encode"
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)

    out_ids = model.generate(
        input_ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        eos_token_id=tokenizer.token_to_id("<|eos|>"),
    )

    continuation = tokenizer.decode(out_ids[0, len(prompt_ids) :].tolist())
    print(args.prompt + continuation)


if __name__ == "__main__":
    main()
