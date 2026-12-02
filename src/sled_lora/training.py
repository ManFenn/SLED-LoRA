from __future__ import annotations

import gc
import math
import random
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from peft import (
    LoraConfig, PeftModel, get_peft_model,
    get_peft_model_state_dict, set_peft_model_state_dict,
)
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

from .features import torch_dtype
from btd_rw.io import read_jsonl, write_json
from .phase_bank import materialize_phase_bank, snapshot_phase_ids

DEFAULT_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
]


class SFTDataset(Dataset):
    def __init__(self, rows: Sequence[dict[str, Any]], tokenizer: Any, max_length: int):
        self.rows = list(rows)
        self.tokenizer = tokenizer
        self.max_length = int(max_length)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        row = self.rows[index]
        prompt = str(row["prompt"]).rstrip() + "\n"
        answer = str(row["answer"]).strip() + (self.tokenizer.eos_token or "")
        prompt_ids = self.tokenizer(prompt, add_special_tokens=True)["input_ids"]
        answer_ids = self.tokenizer(answer, add_special_tokens=False)["input_ids"]
        if len(answer_ids) >= self.max_length:
            answer_ids = answer_ids[: self.max_length - 1]
            prompt_ids = prompt_ids[:1]
        else:
            prompt_ids = prompt_ids[: self.max_length - len(answer_ids)]
        input_ids = prompt_ids + answer_ids
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.ones(len(input_ids), dtype=torch.long),
            "labels": torch.tensor([-100] * len(prompt_ids) + answer_ids, dtype=torch.long),
        }


def pad_batch(batch: Sequence[dict[str, torch.Tensor]], pad_token_id: int) -> dict[str, torch.Tensor]:
    length = max(len(row["input_ids"]) for row in batch)
    input_ids, masks, labels = [], [], []
    for row in batch:
        padding = length - len(row["input_ids"])
        input_ids.append(torch.cat([
            row["input_ids"], torch.full((padding,), pad_token_id, dtype=torch.long),
        ]))
        masks.append(torch.cat([
            row["attention_mask"], torch.zeros(padding, dtype=torch.long),
        ]))
        labels.append(torch.cat([
            row["labels"], torch.full((padding,), -100, dtype=torch.long),
        ]))
    return {
        "input_ids": torch.stack(input_ids),
        "attention_mask": torch.stack(masks),
        "labels": torch.stack(labels),
    }


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _load_rows_by_phase(assignments_dir: str | Path) -> dict[int, list[dict[str, Any]]]:
    result: dict[int, list[dict[str, Any]]] = {}
    for path in sorted(Path(assignments_dir).glob("phase_*.jsonl")):
        phase = int(path.stem.rsplit("_", 1)[-1])
        result[phase] = list(read_jsonl(path))
    if not result:
        raise FileNotFoundError(f"no assignment phases under {assignments_dir}")
    return result


def _train_phase(
    model: Any, tokenizer: Any, rows: Sequence[dict[str, Any]], config: dict[str, Any],
    device: torch.device, seed: int,
) -> dict[str, Any]:
    dataset = SFTDataset(rows, tokenizer, int(config["max_seq_len"]))
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        dataset, batch_size=int(config["batch_size"]), shuffle=True, generator=generator,
        collate_fn=lambda batch: pad_batch(batch, int(tokenizer.pad_token_id)),
    )
    if not len(loader):
        return {"row_count": 0, "optimizer_steps": 0, "final_loss": None}
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        trainable, lr=float(config["learning_rate"]), weight_decay=float(config["weight_decay"]),
    )
    batches = max(1, int(len(loader) * float(config["epochs"])))
    accumulation = max(1, int(config["grad_accum"]))
    updates = max(1, math.ceil(batches / accumulation))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, int(updates * float(config["warmup_ratio"])), updates,
    )
    optimizer.zero_grad(set_to_none=True)
    iterator = iter(loader)
    final_loss, optimizer_steps = None, 0
    for batch_index in range(batches):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at batch {batch_index}")
        final_loss = float(loss.item())
        (loss / accumulation).backward()
        if (batch_index + 1) % accumulation == 0 or batch_index + 1 == batches:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            optimizer_steps += 1
    del optimizer, scheduler, loader, dataset
    return {
        "row_count": len(rows), "optimizer_steps": optimizer_steps,
        "final_loss": final_loss,
    }


def train_adapter_bank(
    model_name_or_path: str, assignments_dir: str | Path, cluster_dir: str | Path,
    output_dir: str | Path, config: dict[str, Any],
    trust_remote_code: bool = False,
    *, save_checkpoints: bool = False,
) -> dict[int, dict[str, torch.Tensor]] | None:
    """Train sequential experts, optionally retaining only their latest CPU states."""
    phases = _load_rows_by_phase(assignments_dir)
    available = sorted({int(row["expert_id"]) for rows in phases.values() for row in rows})
    router_phases = snapshot_phase_ids(cluster_dir)
    if sorted(phases) != router_phases:
        raise ValueError(
            f"assignment phases {sorted(phases)} do not match router phases {router_phases}"
        )
    output = Path(output_dir)
    history_root = output / "expert_history"
    if history_root.exists() or (output / "phase_banks").exists():
        raise FileExistsError(
            f"refusing to mix a new run with an existing adapter history under {output}"
        )
    if not save_checkpoints and (output / "training_summary.json").exists():
        raise FileExistsError(f"a result-only run already exists under {output}")
    device = torch.device(str(config.get("device", "cuda")))
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, use_fast=True, trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    expert_summaries: dict[int, list[dict[str, Any]]] = {
        expert_id: [] for expert_id in available
    }
    current_checkpoints: dict[int, Path] = {}
    current_states: dict[int, dict[str, torch.Tensor]] = {}
    training_log: list[dict[str, Any]] = []
    phase_banks: list[dict[str, Any]] = []
    expert_seed = int(config["seed"])
    for phase, rows in sorted(phases.items()):
        phase_experts = sorted({int(row["expert_id"]) for row in rows})
        for expert_id in phase_experts:
            selected_rows = [row for row in rows if int(row["expert_id"]) == expert_id]
            _seed_everything(expert_seed + phase)
            base_model = AutoModelForCausalLM.from_pretrained(
                model_name_or_path,
                torch_dtype=torch_dtype(str(config["dtype"])),
                trust_remote_code=trust_remote_code,
            )
            base_model.to(device)
            base_model.config.use_cache = False
            if bool(config["gradient_checkpointing"]):
                base_model.gradient_checkpointing_enable()
                if hasattr(base_model, "enable_input_require_grads"):
                    base_model.enable_input_require_grads()
            previous = current_checkpoints.get(expert_id)
            resumed_in_memory = not save_checkpoints and expert_id in current_states
            if previous is None:
                lora = LoraConfig(
                    r=int(config["lora_r"]), lora_alpha=int(config["lora_alpha"]),
                    lora_dropout=float(config["lora_dropout"]), bias="none",
                    task_type="CAUSAL_LM",
                    target_modules=list(config.get("target_modules", DEFAULT_TARGET_MODULES)),
                )
                model = get_peft_model(base_model, lora)
                if resumed_in_memory:
                    set_peft_model_state_dict(model, current_states[expert_id])
            else:
                model = PeftModel.from_pretrained(
                    base_model, previous, is_trainable=True,
                )
            model.train()
            phase_summary = _train_phase(
                model, tokenizer, selected_rows, config, device, expert_seed + phase,
            )
            phase_summary.update({
                "phase_id": phase,
                "resumed_from": "memory" if resumed_in_memory else (None if previous is None else previous.name),
            })
            expert_summaries[expert_id].append(phase_summary)
            training_log.append({"expert_id": expert_id, **phase_summary})
            print({"phase": phase, "expert": expert_id, **phase_summary}, flush=True)
            if save_checkpoints:
                checkpoint_dir = (
                    history_root / f"expert_{expert_id:03d}" / f"after_phase_{phase:02d}"
                )
                checkpoint_dir.mkdir(parents=True, exist_ok=False)
                model.save_pretrained(checkpoint_dir, safe_serialization=True)
                current_checkpoints[expert_id] = checkpoint_dir
            else:
                current_states[expert_id] = {
                    name: tensor.detach().cpu().clone()
                    for name, tensor in get_peft_model_state_dict(model).items()
                }
            del model, base_model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if save_checkpoints:
            phase_banks.append(
                materialize_phase_bank(cluster_dir, history_root, output, phase)
            )

    if not save_checkpoints:
        write_json(output / "training_summary.json", {
            "training_seed": expert_seed, "saved_weights": False,
            "trained_experts": available, "training": config,
            "phase_training": training_log,
        })
        return current_states

    summaries: list[dict[str, Any]] = []
    for expert_id in available:
        phase_summaries = expert_summaries[expert_id]
        summary = {
            "expert_id": expert_id,
            "training_seed": expert_seed,
            "phase_count": len(phase_summaries),
            "row_count": sum(item["row_count"] for item in phase_summaries),
            "phase_training": phase_summaries,
            "training": {
                key: config[key] for key in (
                    "batch_size", "grad_accum", "epochs", "max_seq_len", "learning_rate",
                    "weight_decay", "warmup_ratio", "lora_r", "lora_alpha", "lora_dropout",
                    "gradient_checkpointing", "dtype",
                )
            },
        }
        write_json(history_root / f"expert_{expert_id:03d}" / "train_summary.json", summary)
        summaries.append(summary)
    write_json(output / "adapter_bank_summary.json", {
        "available_experts": available,
        "trained_experts": available,
        "phase_banks": [
            {
                "phase_id": int(manifest["phase_id"]),
                "deployable_expert_ids": manifest["deployable_expert_ids"],
            }
            for manifest in phase_banks
        ],
        "experts": summaries,
        "evaluation_contract": (
            "Each phase bank contains only adapter states available after that phase. "
            "No later adapter update is visible to an earlier phase."
        ),
    })
