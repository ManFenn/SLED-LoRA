from __future__ import annotations

import argparse
from pathlib import Path

from btd_rw.io import read_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run strict phase-causal evaluation. By default this also builds the "
            "lower-triangular continual-learning matrix."
        )
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--stream-root", required=True)
    parser.add_argument("--feature-root", required=True)
    parser.add_argument("--cluster", required=True)
    parser.add_argument("--adapters", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--diagonal-only", action="store_true",
        help="Evaluate only phase t with its phase-t router and adapter bank.",
    )
    args = parser.parse_args()
    from sled_lora.inference import evaluate_adapter_bank

    config = read_config(args.config)
    feature = config["feature"]
    evaluation = config["evaluation"]
    setting = "embedding" if feature["mode"] == "embedding" else f"bypass_L{int(feature['bypass_block']):02d}"
    metrics = evaluate_adapter_bank(
        str(config["model"]), Path(args.stream_root) / "stream" / "test",
        Path(args.feature_root) / "test" / setting, args.cluster, args.adapters,
        args.output, dict(config["rmed"]), batch_size=int(evaluation["batch_size"]),
        max_length=int(evaluation["max_length"]), dtype=str(evaluation["dtype"]),
        device=str(evaluation["device"]),
        trust_remote_code=bool(config.get("trust_remote_code", False)),
        continual_matrix=not args.diagonal_only,
    )
    print(metrics)


if __name__ == "__main__":
    main()
