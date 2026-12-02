from __future__ import annotations

import argparse

from btd_rw.io import read_config


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SLED experts without saved weights, then test the final model."
    )
    parser.add_argument("--config", required=True)
    parser.add_argument("--assignments", required=True)
    parser.add_argument("--cluster", required=True)
    parser.add_argument("--output", required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--final-test", action="store_true",
        help="Explicitly select the default: RAM-only adapters and immediate final testing.",
    )
    mode.add_argument(
        "--save-phase-checkpoints", action="store_true",
        help="Opt in to saved phase banks for separate historical evaluation; uses extra disk space.",
    )
    parser.add_argument("--stream-root")
    parser.add_argument("--feature-root")
    args = parser.parse_args()
    if not args.save_phase_checkpoints and (not args.stream_root or not args.feature_root):
        parser.error("default final testing requires --stream-root and --feature-root")
    from sled_lora.training import train_adapter_bank

    config = read_config(args.config)
    states = train_adapter_bank(
        str(config["model"]), args.assignments, args.cluster, args.output,
        dict(config["training"]),
        trust_remote_code=bool(config.get("trust_remote_code", False)),
        save_checkpoints=args.save_phase_checkpoints,
    )
    if not args.save_phase_checkpoints:
        from pathlib import Path
        from sled_lora.inference import evaluate_final_states

        feature = config["feature"]
        setting = "embedding" if feature["mode"] == "embedding" else f"bypass_L{int(feature['bypass_block']):02d}"
        metrics = evaluate_final_states(
            str(config["model"]), Path(args.stream_root) / "stream" / "test",
            Path(args.feature_root) / "test" / setting, args.cluster, states,
            args.output, dict(config["rmed"]), dict(config["training"]),
            dict(config["evaluation"]),
            trust_remote_code=bool(config.get("trust_remote_code", False)),
        )
        print(metrics, flush=True)


if __name__ == "__main__":
    main()
