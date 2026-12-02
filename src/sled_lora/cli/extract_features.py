from __future__ import annotations

import argparse
from pathlib import Path

from btd_rw.io import read_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract Embedding or one bypass-block feature stream.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stream-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=["train", "validation", "test", "all"], default="all")
    parser.add_argument("--mode", choices=["embedding", "bypass"], default=None)
    parser.add_argument("--bypass-block", type=int, default=None)
    args = parser.parse_args()
    from sled_lora.features import extract_stream

    config = read_config(args.config)
    feature = dict(config["feature"])
    mode = args.mode or str(feature["mode"])
    bypass_block = args.bypass_block if args.bypass_block is not None else feature.get("bypass_block")
    splits = ["train", "validation", "test"] if args.split == "all" else [args.split]
    for split in splits:
        extract_stream(
            str(config["model"]), Path(args.stream_root) / "stream" / split,
            Path(args.output) / split, mode=mode, bypass_block=bypass_block,
            batch_size=int(feature["batch_size"]), max_length=int(feature["max_length"]),
            dtype=str(feature["dtype"]), device=str(feature["device"]),
            trust_remote_code=bool(config.get("trust_remote_code", False)),
        )


if __name__ == "__main__":
    main()
