from __future__ import annotations

import argparse
from pathlib import Path

from btd_rw.io import read_config
from sled_lora.rmed import cluster_stream


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one sequential R-MED clustering pass.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--stream-root", required=True)
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = read_config(args.config)
    feature = config["feature"]
    setting = "embedding" if feature["mode"] == "embedding" else f"bypass_L{int(feature['bypass_block']):02d}"
    cluster_stream(
        Path(args.stream_root) / "stream" / "train",
        Path(args.feature_root) / "train" / setting,
        args.output, dict(config["rmed"]),
    )


if __name__ == "__main__":
    main()
