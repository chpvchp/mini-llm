"""Retrain the byte-level BPE tokenizer from raw .txt files.

Usage:
    .venv/bin/python tokenizer_model/tokenizer_llm.py
    .venv/bin/python tokenizer_model/tokenizer_llm.py --data-dir /path/to/corpus --out tokenizer_model/tokenizer.json
"""

import argparse
from pathlib import Path

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as ByteLevelDecoder


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        default="/home/chp/projects/get_data_huggingface/datasets",
        help="thư mục chứa các file .txt để train tokenizer",
    )
    parser.add_argument(
        "--out",
        default="tokenizer_model/tokenizer.json",
        help="đường dẫn lưu tokenizer (mặc định: tokenizer chuẩn của repo)",
    )
    args = parser.parse_args()

    # 1. Gom tất cả file .txt và kiểm tra
    data_dir = Path(args.data_dir)
    txt_files = [str(p) for p in data_dir.glob("*.txt")]

    if not txt_files:
        raise FileNotFoundError(f"Không tìm thấy file .txt nào trong {data_dir}")

    # 2. Khởi tạo Byte-level BPE
    tokenizer = Tokenizer(BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    tokenizer.decoder = ByteLevelDecoder()

    # 3. Cấu hình trainer
    trainer = BpeTrainer(
        vocab_size=4096,
        min_frequency=2,
        special_tokens=[
            "<|pad|>",
            "<|unk|>",
            "<|bos|>",
            "<|eos|>",
            # Chat-template tokens for SFT (--train-type sft); <|end|> closes
            # every turn, <|eos|> ends the whole conversation.
            "<|system|>",
            "<|user|>",
            "<|assistant|>",
            "<|end|>",
        ],
    )

    # 4. Train trực tiếp trên nhiều file .txt
    tokenizer.train(files=txt_files, trainer=trainer)

    # 5. Đảm bảo thư mục output tồn tại trước khi lưu
    output_path = Path(args.out)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(output_path))
    print(f"Đã train xong từ {len(txt_files)} file và lưu tại {output_path}")


if __name__ == "__main__":
    main()
