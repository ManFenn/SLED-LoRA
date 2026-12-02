from __future__ import annotations

import argparse

from .stream import build_btd_rw
from .data import load_public_records
from .io import read_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the public BTD-RW 80/10/10 stream.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    records = load_public_records(config["sources"])
    metadata = build_btd_rw(records, args.output, config["btd_rw"])
    print(metadata["split_counts"])


if __name__ == "__main__":
    main()
