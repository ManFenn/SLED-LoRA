from __future__ import annotations

import gc
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from transformers import AutoModelForCausalLM, AutoTokenizer

from .features import torch_dtype
from btd_rw.io import phase_files, phase_id, read_jsonl, write_csv, write_json, write_jsonl
from .metrics import matrix_rows, summarize_continual_matrix
from .phase_bank import deployable_expert_ids, load_phase_bank, phase_adapter_paths
from .rmed import route_frozen

LETTERS = "ABCDEFGHIJ"


def evaluate_final_states(
    model_name_or_path: str, stream_dir: str | Path, feature_dir: str | Path,
    cluster_dir: str | Path, states: dict[int, dict[str, torch.Tensor]],
    output_dir: str | Path, params: dict[str, Any], training: dict[str, Any],
    evaluation: dict[str, Any], *, trust_remote_code: bool = False,
) -> dict[str, Any]:
    """Score the entire test split with final in-memory expert states only."""
    snapshots = sorted((Path(cluster_dir) / "snapshots").glob("phase_*.npz"))
    if not snapshots:
        raise FileNotFoundError("no final router snapshot")
    final_phase = phase_id(snapshots[-1])
    rows: list[dict[str, Any]] = []
    for path in phase_files(stream_dir):
        rows.extend(_route_test_phase(
            stream_dir, feature_dir, cluster_dir, params,
            test_phase=phase_id(path), checkpoint_phase=final_phase,
        ))
    if not rows:
        raise ValueError("the full test split is empty")
    groups: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[int(row["primary_expert"])].append(row)
    missing = set(groups) - set(states)
    if missing:
        raise ValueError(f"missing final adapter states for experts {sorted(missing)}")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, use_fast=True, trust_remote_code=trust_remote_code,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    target = torch.device(str(evaluation["device"]))
    base = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, torch_dtype=torch_dtype(str(evaluation["dtype"])),
        trust_remote_code=trust_remote_code,
    ).to(target)
    model = get_peft_model(base, LoraConfig(
        r=int(training["lora_r"]), lora_alpha=int(training["lora_alpha"]),
        lora_dropout=float(training["lora_dropout"]), bias="none",
        task_type="CAUSAL_LM", target_modules=list(training["target_modules"]),
    ))
    model.eval()
    scored: list[dict[str, Any]] = []
    for expert_id, group in sorted(groups.items()):
        set_peft_model_state_dict(model, states[expert_id])
        scored.extend(_score_group(
            model, tokenizer, group, int(evaluation["batch_size"]),
            int(evaluation["max_length"]), target,
        ))
    output = Path(output_dir)
    metrics = {
        "accuracy": sum(int(row["correct"]) for row in scored) / len(scored),
        "correct": sum(int(row["correct"]) for row in scored),
        "count": len(scored), "final_checkpoint_phase": final_phase,
        "training_seed": int(training["seed"]),
        "evaluation": "final-model full-test sample-weighted accuracy",
        "saved_weights": False,
    }
    write_csv(output / "metrics_by_phase.csv", _aggregate(scored, "phase_id"))
    write_csv(output / "metrics_by_class.csv", _aggregate(scored, "class_name"))
    write_json(output / "overall_metrics.json", metrics)
    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return metrics


def _route_test_phase(
    stream_dir: str | Path, feature_dir: str | Path, cluster_dir: str | Path,
    params: dict[str, Any], *, test_phase: int, checkpoint_phase: int,
) -> list[dict[str, Any]]:
    stream_path = Path(stream_dir) / f"phase_{test_phase:02d}.jsonl"
    feature_path = Path(feature_dir) / f"phase_{test_phase:02d}.npz"
    snapshot_path = Path(cluster_dir) / "snapshots" / f"phase_{checkpoint_phase:02d}.npz"
    if not stream_path.exists() or not feature_path.exists() or not snapshot_path.exists():
        raise FileNotFoundError(
            f"missing stream/features/router for test phase {test_phase}, "
            f"checkpoint phase {checkpoint_phase}"
        )
    rows = list(read_jsonl(stream_path))
    features = np.load(feature_path, allow_pickle=True)
    feature_uids = [str(value) for value in features["sample_uid"].tolist()]
    row_uids = [str(row["sample_uid"]) for row in rows]
    if feature_uids != row_uids:
        raise ValueError(f"sample order mismatch in test phase {test_phase}")
    routes = route_frozen(
        features["features"].astype(np.float32),
        np.load(snapshot_path, allow_pickle=True),
        params,
    )
    routed: list[dict[str, Any]] = []
    for row, route in zip(rows, routes):
        output = dict(row)
        output.update(route)
        output["checkpoint_phase"] = checkpoint_phase
        output["test_phase"] = test_phase
        routed.append(output)
    return routed


def _validate_phase_pair(
    cluster_dir: str | Path, adapter_bank: str | Path, phase: int,
) -> None:
    snapshot_path = Path(cluster_dir) / "snapshots" / f"phase_{phase:02d}.npz"
    router_experts = deployable_expert_ids(snapshot_path)
    _, manifest = load_phase_bank(adapter_bank, phase)
    bank_experts = [int(value) for value in manifest["deployable_expert_ids"]]
    if router_experts != bank_experts:
        raise ValueError(
            f"phase {phase} router/bank mismatch: {router_experts} != {bank_experts}"
        )


def _pad_prompts(
    tokenizer: Any, rows: Sequence[dict[str, Any]], max_length: int, device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[list[str]]]:
    prompts = [str(row["prompt"]).rstrip() + "\n" for row in rows]
    encoded = tokenizer(
        prompts, padding=True, truncation=True, max_length=max_length, return_tensors="pt",
    )
    choices = [list(LETTERS[:len(row["options"])]) for row in rows]
    return {key: value.to(device) for key, value in encoded.items()}, choices


def _choice_token_ids(tokenizer: Any, letters: Sequence[str]) -> dict[str, int]:
    result = {}
    for letter in letters:
        token_ids = tokenizer(letter, add_special_tokens=False)["input_ids"]
        if not token_ids:
            raise ValueError(f"choice {letter} has no token ID")
        result[letter] = int(token_ids[0])
    return result


@torch.no_grad()
def _score_group(
    model: Any, tokenizer: Any, rows: Sequence[dict[str, Any]], batch_size: int,
    max_length: int, device: torch.device,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for start in range(0, len(rows), batch_size):
        batch_rows = list(rows[start:start + batch_size])
        encoded, choices = _pad_prompts(tokenizer, batch_rows, max_length, device)
        logits = model(**encoded, use_cache=True).logits[:, -1, :].float()
        for index, row in enumerate(batch_rows):
            token_ids = _choice_token_ids(tokenizer, choices[index])
            choice_logits = torch.tensor(
                [float(logits[index, token_ids[letter]]) for letter in choices[index]],
                dtype=torch.float32,
            )
            probabilities = torch.softmax(choice_logits, dim=0).tolist()
            prediction = choices[index][int(torch.argmax(choice_logits))]
            output = dict(row)
            output.update({
                "prediction": prediction,
                "correct": int(prediction == str(row["answer"]).strip().upper()),
                "choice_probabilities": {
                    letter: float(probability)
                    for letter, probability in zip(choices[index], probabilities)
                },
            })
            scored.append(output)
    return scored


def _aggregate(rows: Sequence[dict[str, Any]], field: str) -> list[dict[str, Any]]:
    groups: dict[str, list[int]] = defaultdict(list)
    for row in rows:
        groups[str(row[field])].append(int(row["correct"]))
    return [
        {field: key, "count": len(values), "accuracy": sum(values) / len(values)}
        for key, values in sorted(groups.items())
    ]


def _evaluate_checkpoint(
    model_name_or_path: str, tokenizer: Any, stream_dir: str | Path,
    feature_dir: str | Path, cluster_dir: str | Path, adapter_bank: str | Path,
    params: dict[str, Any], *, checkpoint_phase: int, test_phases: Sequence[int],
    batch_size: int, max_length: int, dtype: str, device: str,
    trust_remote_code: bool,
) -> list[dict[str, Any]]:
    _validate_phase_pair(cluster_dir, adapter_bank, checkpoint_phase)
    rows: list[dict[str, Any]] = []
    for test_phase in test_phases:
        rows.extend(_route_test_phase(
            stream_dir, feature_dir, cluster_dir, params,
            test_phase=test_phase, checkpoint_phase=checkpoint_phase,
        ))
    expert_ids = sorted({int(row["primary_expert"]) for row in rows})
    paths = phase_adapter_paths(adapter_bank, checkpoint_phase, expert_ids)
    target = torch.device(device)
    base = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        torch_dtype=torch_dtype(dtype),
        trust_remote_code=trust_remote_code,
    ).to(target)
    names = {expert_id: f"expert_{expert_id:03d}" for expert_id in expert_ids}
    first = expert_ids[0]
    model = PeftModel.from_pretrained(
        base, paths[first], adapter_name=names[first], is_trainable=False,
    )
    for expert_id in expert_ids[1:]:
        model.load_adapter(paths[expert_id], adapter_name=names[expert_id], is_trainable=False)
    model.eval()

    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for index, row in enumerate(rows):
        output = dict(row)
        output["evaluation_index"] = index
        grouped[int(row["primary_expert"])].append(output)
    scored: list[dict[str, Any]] = []
    for expert_id in expert_ids:
        model.set_adapter(names[expert_id])
        scored.extend(_score_group(
            model, tokenizer, grouped[expert_id], batch_size, max_length, target,
        ))
    scored.sort(key=lambda row: int(row.pop("evaluation_index")))

    del model, base
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return scored


def evaluate_adapter_bank(
    model_name_or_path: str, stream_dir: str | Path, feature_dir: str | Path,
    cluster_dir: str | Path, adapter_bank: str | Path, output_dir: str | Path,
    params: dict[str, Any], *, batch_size: int, max_length: int,
    dtype: str, device: str, trust_remote_code: bool = False,
    continual_matrix: bool = True,
) -> dict[str, Any]:
    """Evaluate phase-matched router geometry and phase-matched adapter banks."""
    phases = [phase_id(path) for path in phase_files(stream_dir)]
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, use_fast=True, trust_remote_code=trust_remote_code,
    )
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_scored: list[dict[str, Any]] = []
    for checkpoint_phase in phases:
        test_phases = (
            [phase for phase in phases if phase <= checkpoint_phase]
            if continual_matrix else [checkpoint_phase]
        )
        all_scored.extend(_evaluate_checkpoint(
            model_name_or_path, tokenizer, stream_dir, feature_dir, cluster_dir,
            adapter_bank, params, checkpoint_phase=checkpoint_phase,
            test_phases=test_phases, batch_size=batch_size, max_length=max_length,
            dtype=dtype, device=device, trust_remote_code=trust_remote_code,
        ))

    strict_rows = [
        row for row in all_scored
        if int(row["checkpoint_phase"]) == int(row["test_phase"])
    ]
    if not strict_rows:
        raise ValueError("strict phase-causal evaluation produced no predictions")
    output = Path(output_dir)
    write_jsonl(output / "predictions.jsonl", strict_rows)
    write_csv(output / "metrics_by_phase.csv", _aggregate(strict_rows, "phase_id"))
    write_csv(output / "metrics_by_class.csv", _aggregate(strict_rows, "class_name"))

    correct = sum(int(row["correct"]) for row in strict_rows)
    metrics: dict[str, Any] = {
        "count": len(strict_rows),
        "correct": correct,
        "accuracy": correct / len(strict_rows),
        "evaluation": (
            "strict phase-causal evaluation with phase-matched router geometry "
            "and phase-matched adapter bank"
        ),
        "future_router_states_visible": False,
        "future_adapter_updates_visible": False,
    }
    if continual_matrix:
        write_jsonl(output / "continual_predictions.jsonl", all_scored)
        rows = matrix_rows(all_scored)
        write_csv(output / "continual_matrix.csv", rows)
        continual = summarize_continual_matrix(rows)
        write_json(output / "continual_metrics.json", continual)
        metrics["continual_metrics"] = continual
    write_json(output / "overall_metrics.json", metrics)
    return metrics
