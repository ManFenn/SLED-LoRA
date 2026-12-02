from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

from .io import stable_hash, write_csv, write_json, write_jsonl


def _smoothstep(value: float) -> float:
    value = min(max(float(value), 0.0), 1.0)
    return 3.0 * value * value - 2.0 * value * value * value


def split_records_801010(
    records: Sequence[dict[str, Any]], seed: int,
) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Deterministic class-stratified 80/10/10 split.

    Cumulative floor boundaries assign ``floor(.8*n)`` rows to train,
    ``floor(.9*n)-floor(.8*n)`` to validation, and the remainder to test.
    """
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in records:
        by_class[str(row["class_name"])].append(dict(row))
    output = {"train": {}, "validation": {}, "test": {}}
    for class_name in sorted(by_class):
        rows = list(by_class[class_name])
        rng = random.Random(seed + int(stable_hash(class_name)[:8], 16))
        rng.shuffle(rows)
        train_end = int(math.floor(0.8 * len(rows)))
        validation_end = int(math.floor(0.9 * len(rows)))
        output["train"][class_name] = rows[:train_end]
        output["validation"][class_name] = rows[train_end:validation_end]
        output["test"][class_name] = rows[validation_end:]
    return output


def _blocks(class_order: Sequence[str], block_size: int) -> list[list[str]]:
    return [list(class_order[start:start + block_size]) for start in range(0, len(class_order), block_size)]


def _templates(num_blocks: int, stable_count: int, transition_count: int) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for block in range(num_blocks):
        for _ in range(stable_count):
            weights = [0.0] * num_blocks
            weights[block] = 1.0
            output.append({
                "phase_type": "stable", "main_block": block, "next_block": None,
                "transition_progress": None, "block_weights": weights,
            })
        if block >= num_blocks - 1:
            continue
        for step in range(1, transition_count + 1):
            progress = step / (transition_count + 1)
            blend = _smoothstep(progress)
            weights = [0.0] * num_blocks
            weights[block] = 1.0 - blend
            weights[block + 1] = blend
            output.append({
                "phase_type": "transition", "main_block": block, "next_block": block + 1,
                "transition_progress": progress, "block_weights": weights,
            })
    return output


def _weighted_without_replacement(
    items: Sequence[str], weights: Sequence[float], count: int, rng: random.Random,
) -> list[str]:
    items, weights = list(items), list(weights)
    selected: list[str] = []
    for _ in range(min(count, len(items))):
        total = sum(max(0.0, weight) for weight in weights)
        threshold = rng.random() * total if total > 0 else -1.0
        cursor, choice = 0.0, rng.randrange(len(items))
        if total > 0:
            for index, weight in enumerate(weights):
                cursor += max(0.0, weight)
                if cursor >= threshold:
                    choice = index
                    break
        selected.append(items.pop(choice))
        weights.pop(choice)
    return selected


def _active_classes(
    template: dict[str, Any], blocks: Sequence[Sequence[str]], pool_sizes: dict[str, int],
    stable_count: int, transition_count: int, rng: random.Random,
) -> list[str]:
    if template["phase_type"] == "stable":
        candidates = [name for name in blocks[int(template["main_block"])] if pool_sizes.get(name, 0)]
        return _weighted_without_replacement(
            candidates, [pool_sizes[name] for name in candidates], stable_count, rng,
        )
    left = [name for name in blocks[int(template["main_block"])] if pool_sizes.get(name, 0)]
    right = [name for name in blocks[int(template["next_block"])] if pool_sizes.get(name, 0)]
    if len(left) + len(right) <= transition_count:
        return left + right
    left_weight = float(template["block_weights"][int(template["main_block"])])
    right_weight = float(template["block_weights"][int(template["next_block"])])
    left_count = min(len(left), int(round(transition_count * left_weight / max(left_weight + right_weight, 1e-12))))
    right_count = min(len(right), transition_count - left_count)
    while left_count + right_count < transition_count:
        if left_count < len(left):
            left_count += 1
        elif right_count < len(right):
            right_count += 1
        else:
            break
    return (
        _weighted_without_replacement(left, [pool_sizes[name] for name in left], left_count, rng)
        + _weighted_without_replacement(right, [pool_sizes[name] for name in right], right_count, rng)
    )


def _dirichlet(alpha: Sequence[float], rng: random.Random) -> list[float]:
    values = [rng.gammavariate(max(float(value), 1e-8), 1.0) for value in alpha]
    total = sum(values)
    return [value / total for value in values] if total > 0 else [1.0 / len(values)] * len(values)


def _allocate(weights: Sequence[float], capacities: Sequence[int], target: int) -> list[int]:
    target = min(int(target), sum(max(0, int(value)) for value in capacities))
    if target <= 0:
        return [0] * len(capacities)
    total = sum(max(0.0, float(value)) for value in weights)
    normalized = [max(0.0, float(value)) / total for value in weights] if total else [1.0 / len(weights)] * len(weights)
    desired = [target * value for value in normalized]
    allocated = [min(int(math.floor(value)), int(capacity)) for value, capacity in zip(desired, capacities)]
    remaining = target - sum(allocated)
    order = sorted(
        range(len(allocated)), key=lambda index: desired[index] - allocated[index], reverse=True,
    )
    for index in order:
        if remaining <= 0:
            break
        if allocated[index] < capacities[index]:
            allocated[index] += 1
            remaining -= 1
    while remaining > 0:
        eligible = [index for index in range(len(allocated)) if allocated[index] < capacities[index]]
        if not eligible:
            break
        for index in eligible:
            if remaining <= 0:
                break
            allocated[index] += 1
            remaining -= 1
    return allocated


def _schedule(
    templates: Sequence[dict[str, Any]], blocks: Sequence[Sequence[str]], pool_sizes: dict[str, int],
    config: dict[str, Any],
) -> list[list[str]]:
    seed = int(config["seed"])
    return [
        _active_classes(
            template, blocks, pool_sizes,
            int(config["stable_classes_per_phase"]),
            int(config["transition_classes_per_phase"]),
            random.Random(seed + 7919 * (phase + 1)),
        )
        for phase, template in enumerate(templates)
    ]


def _build_split(
    name: str, pools: dict[str, list[dict[str, Any]]], class_order: Sequence[str],
    blocks: Sequence[Sequence[str]], templates: Sequence[dict[str, Any]], output: Path,
    config: dict[str, Any],
) -> dict[str, Any]:
    sizes = {class_name: len(pools.get(class_name, [])) for class_name in class_order}
    planned = _schedule(templates, blocks, sizes, config)
    windows: dict[str, list[int]] = defaultdict(list)
    for phase, active in enumerate(planned):
        for class_name in active:
            windows[class_name].append(phase)
    missing = [class_name for class_name, size in sizes.items() if size and not windows[class_name]]
    if missing:
        raise RuntimeError(f"classes never activated: {missing}")
    final_phase = {class_name: max(phases) for class_name, phases in windows.items()}
    class_to_block = {class_name: block for block, names in enumerate(blocks) for class_name in names}
    pointers = {class_name: 0 for class_name in class_order}
    permutations: dict[str, list[int]] = {}
    split_offset = {"train": 0, "validation": 50021, "test": 99991}[name]
    for index, class_name in enumerate(class_order):
        permutation = list(range(sizes[class_name]))
        random.Random(int(config["seed"]) + split_offset + 10007 * (index + 1)).shuffle(permutation)
        permutations[class_name] = permutation

    output.mkdir(parents=True, exist_ok=True)
    phase_manifest: list[dict[str, Any]] = []
    summary: list[dict[str, Any]] = []
    for phase, template in enumerate(templates):
        rng = random.Random(int(config["seed"]) + split_offset + 7919 * (phase + 1))
        remaining = {class_name: sizes[class_name] - pointers[class_name] for class_name in class_order}
        active = [class_name for class_name in planned[phase] if remaining[class_name] > 0]
        rows: list[dict[str, Any]] = []
        mix: dict[str, Any] = {}
        if active:
            alpha = [
                float(config["alpha_base"])
                + float(config["alpha_scale"])
                * float(template["block_weights"][class_to_block[class_name]])
                * (remaining[class_name] / max(sizes[class_name], 1)) ** float(config["capacity_temperature"])
                for class_name in active
            ]
            weights = _dirichlet(alpha, rng)
            forced = [remaining[class_name] if phase == final_phase[class_name] else 0 for class_name in active]
            optional_capacity = [remaining[class_name] - forced[index] for index, class_name in enumerate(active)]
            target = sum(
                math.ceil(remaining[class_name] / max(1, sum(1 for value in windows[class_name] if value >= phase)))
                for index, class_name in enumerate(active) if forced[index] == 0
            )
            allocated_optional = _allocate(weights, optional_capacity, target)
            allocated = [forced[index] + allocated_optional[index] for index in range(len(active))]
            for index, class_name in enumerate(active):
                count = int(allocated[index])
                mix[class_name] = {
                    "block_id": class_to_block[class_name],
                    "dirichlet_alpha": float(alpha[index]),
                    "mixture_weight": float(weights[index]),
                    "allocated": count,
                }
                selected = permutations[class_name][pointers[class_name]:pointers[class_name] + count]
                pointers[class_name] += count
                for local, source_index in enumerate(selected):
                    row = dict(pools[class_name][source_index])
                    row.update({
                        "phase_id": phase, "phase_type": template["phase_type"],
                        "block_id": class_to_block[class_name], "btd_rw_split": name,
                        "phase_class_local_index": local,
                    })
                    rows.append(row)
        rng.shuffle(rows)
        for index, row in enumerate(rows):
            row["phase_local_index"] = index
        write_jsonl(output / f"phase_{phase:02d}.jsonl", rows)
        counts = Counter(row["class_name"] for row in rows)
        phase_info = {
            "phase_id": phase, "phase_type": template["phase_type"],
            "main_block": template["main_block"], "next_block": template["next_block"],
            "transition_progress": template["transition_progress"],
            "block_weights": template["block_weights"], "active_classes": active,
            "row_count": len(rows), "count_by_class": dict(counts), "mixture": mix,
        }
        phase_manifest.append(phase_info)
        summary.append({
            "phase_id": phase, "phase_type": template["phase_type"],
            "row_count": len(rows), "active_class_count": len(active),
        })
    leftovers = {class_name: sizes[class_name] - pointers[class_name] for class_name in class_order}
    leftovers = {key: value for key, value in leftovers.items() if value}
    if leftovers:
        raise RuntimeError(f"BTD-RW did not consume all {name} records: {leftovers}")
    manifest = {
        "split": name, "row_count": sum(sizes.values()), "class_pool_sizes": sizes,
        "planned_active_classes": planned, "phases": phase_manifest,
    }
    write_json(output / "manifest.json", manifest)
    write_csv(output / "phase_summary.csv", summary)
    return manifest


def build_btd_rw(
    records: Sequence[dict[str, Any]], output_dir: str | Path, config: dict[str, Any],
) -> dict[str, Any]:
    """Build a BTD-RW stream with a fixed class-stratified 80/10/10 split."""
    if not records:
        raise ValueError("no records supplied")
    required = {
        "seed", "block_size", "stable_phases_per_block", "transition_phases_between_blocks",
        "stable_classes_per_phase", "transition_classes_per_phase", "alpha_base",
        "alpha_scale", "capacity_temperature",
    }
    missing = sorted(required - set(config))
    if missing:
        raise ValueError(f"missing BTD-RW parameters: {missing}")
    seed = int(config["seed"])
    class_order = sorted({str(row["class_name"]) for row in records})
    random.Random(seed).shuffle(class_order)
    blocks = _blocks(class_order, int(config["block_size"]))
    templates = _templates(
        len(blocks), int(config["stable_phases_per_block"]),
        int(config["transition_phases_between_blocks"]),
    )
    split_pools = split_records_801010(records, seed)
    output = Path(output_dir)
    manifests = {
        split: _build_split(
            split, split_pools[split], class_order, blocks, templates,
            output / "stream" / split, config,
        )
        for split in ("train", "validation", "test")
    }
    metadata = {
        "generator": "BTD-RW", "split_policy": {
            "strategy": "class_stratified_deterministic", "ratios": [0.8, 0.1, 0.1],
            "split_order": ["train", "validation", "test"],
            "rounding": "cumulative_floor_boundaries", "seed": seed,
        },
        "class_design": {
            "class_count": len(class_order), "class_order": class_order,
            "blocks": blocks, "phase_count": len(templates), "phase_templates": templates,
        },
        "split_counts": {split: manifest["row_count"] for split, manifest in manifests.items()},
    }
    if sum(metadata["split_counts"].values()) != len(records):
        raise RuntimeError("split row counts do not match loaded records")
    write_json(output / "metadata.json", metadata)
    return metadata
