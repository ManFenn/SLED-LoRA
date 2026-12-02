# [AAAI 2027] SLED-LoRA: Streaming LoRA Expert Discovery for Metadata-Free Continual Adaptation of Large Language Models

English | [简体中文](README.zh-CN.md) | [Paper (PDF)](assets/SLED-LoRA-arXiv-Preprint.pdf)

Streaming LoRA expert discovery for metadata-free continual adaptation. SLED-LoRA discovers and routes experts from frozen model features without task or class IDs or a learned router.

![SLED-LoRA overview: BTD-WR data stream, frozen feature extraction, R-MED expert discovery, LoRA training, and single-expert inference](assets/sled-lora-overview.png)

**The PowerPoint is open too!** [SLED-LoRA Framework / SLED-LoRA 框架图 (editable PPTX)](assets/SLED-LoRA%E6%A1%86%E6%9E%B6%E5%9B%BE-SLED-LoRA-Framework.pptx)

We drew this comic-style figure by hand, with very little help from AI. Feel free to reuse or remix the template. If you use it, pretty please cite our paper!

One more thing: SLED-LoRA is clustering-based and sensitive to its [hyperparameters](configs/sled_lora/qwen3_4b.yaml). Got a score in mind? Time to turn those knobs.

R-MED reuses compatible experts, adds experts when uncovered samples provide enough evidence, and shares ambiguous boundary samples across neighboring training pools. Inference activates one adapter per sample.

## Installation

Use Python 3.10 or newer. The default Qwen3-4B run requires a CUDA GPU with BF16 support and a compatible PyTorch build. Run the commands from the repository root:

```bash
python -m pip install -e '.[data,model]'
```

To build only the data stream, install `.[data]` instead; no GPU is needed.

## Quick Start

### 1. Build the Data Stream

```bash
btd-rw --config configs/stream/b3t2.yaml --output runs/b3t2
```

The BTD-WR generator combines the available splits of MMLU-Pro and CMMLU, then re-splits samples by class into **80% train, 10% validation, and 10% test**. The default B3T2 stream has 19 classes and 19 phases. The stream seed controls both split membership and stream order; it is separate from the training seed.

### 2. Train and Test SLED-LoRA

```bash
sled-extract --config configs/sled_lora/qwen3_4b.yaml \
  --stream-root runs/b3t2 --output runs/features --split all

sled-cluster --config configs/sled_lora/qwen3_4b.yaml \
  --stream-root runs/b3t2 --feature-root runs/features --output runs/cluster

sled-train --config configs/sled_lora/qwen3_4b.yaml \
  --assignments runs/cluster/assignments --cluster runs/cluster \
  --stream-root runs/b3t2 --feature-root runs/features --output runs/final_test
```

Clustering uses only training features. After sequential training, `sled-train` immediately evaluates the final router and adapters on the **entire test split**. It writes sample-weighted accuracy to `runs/final_test/overall_metrics.json`, along with per-class and per-phase metrics and a training summary. **No checkpoints, model weights, or optimizer states are saved by default.** Interrupted runs cannot resume in this mode.

## Configuration

| File | Defaults |
| --- | --- |
| [`configs/stream/b3t2.yaml`](configs/stream/b3t2.yaml) | B3T2, stream seed `0` |
| [`configs/sled_lora/qwen3_4b.yaml`](configs/sled_lora/qwen3_4b.yaml) | Qwen3-4B, bypass block `29` (zero-based), training seed `0`, learning rate `1e-4`, batch size `8`, gradient accumulation `1`, one epoch per expert per phase |

R-MED determines the expert count from the stream; **K is not fixed**. For a local copy of the backbone, set `model` to its directory in the SLED-LoRA configuration.

## Discussion

Not every design choice in SLED-LoRA improves results on every data stream. We encourage you to try simpler variants on your own streams, for example by disabling boundary copying, removing size-aware assignment, or replacing adaptive radii with a fixed radius. Keep the components that help in your setting.

## Citation

<!-- Add the paper link and BibTeX once the paper is publicly available. -->

## License

[MIT](LICENSE)
