from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from btd_rw.io import read_jsonl, write_csv, write_json, write_jsonl

EPS = 1e-8


def normalize_rows(values: np.ndarray) -> np.ndarray:
    values = values.astype(np.float32, copy=False)
    return values / np.clip(np.linalg.norm(values, axis=1, keepdims=True), EPS, None)


def normalize_vector(value: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(value))
    return value.astype(np.float32) if norm < EPS else (value / norm).astype(np.float32)


def group_center(values: np.ndarray, indices: np.ndarray) -> np.ndarray:
    return normalize_vector(values[indices].sum(axis=0))


def cosine_distortion(
    values: np.ndarray, indices: np.ndarray, center: np.ndarray | None = None,
) -> float:
    indices = np.asarray(indices, dtype=np.int64)
    if not len(indices):
        return 0.0
    center = group_center(values, indices) if center is None else center
    return float(max(0.0, len(indices) - float(np.sum(values[indices] @ center))))


def bisect_spherical_2means(
    values: np.ndarray, indices: np.ndarray, max_iter: int = 8,
) -> list[np.ndarray]:
    indices = np.asarray(indices, dtype=np.int64)
    if len(indices) < 4:
        return [indices]
    subset = values[indices]
    first = 0
    second = int(np.argmin(subset @ subset[first]))
    if first == second:
        return [indices]
    centers = [subset[first].copy(), subset[second].copy()]
    labels = np.full(len(indices), -1, dtype=np.int64)
    for _ in range(max_iter):
        updated = (subset @ centers[1] > subset @ centers[0]).astype(np.int64)
        if np.array_equal(updated, labels):
            break
        labels = updated
        for label in (0, 1):
            members = np.where(labels == label)[0]
            if len(members):
                centers[label] = normalize_vector(subset[members].sum(axis=0))
    groups = [indices[np.where(labels == label)[0]] for label in (0, 1)]
    return groups if all(len(group) for group in groups) else [indices]


def mdl_penalty(reference_radius: float, seen: int, active: int, scale: float) -> float:
    return float(
        max(scale, 1e-6) * max(reference_radius, 1e-4)
        * math.log(max(seen, 1) + 1.0) * math.log(max(active, 0) + 2.0)
    )


def recursive_residual_split(
    values: np.ndarray, indices: np.ndarray, *, min_child: int,
    split_penalty: float, max_iter: int,
) -> tuple[list[np.ndarray], list[dict[str, Any]]]:
    groups = [np.asarray(indices, dtype=np.int64)]
    events: list[dict[str, Any]] = []
    cursor = 0
    while cursor < len(groups):
        parent = groups[cursor]
        if len(parent) < 2 * max(min_child, 2):
            cursor += 1
            continue
        children = bisect_spherical_2means(values, parent, max_iter=max_iter)
        if len(children) != 2:
            cursor += 1
            continue
        gain = cosine_distortion(values, parent) - sum(cosine_distortion(values, child) for child in children)
        accepted = min(map(len, children)) >= min_child and gain > split_penalty
        events.append({
            "parent_size": len(parent), "smallest_child": min(map(len, children)),
            "split_gain": float(gain), "split_penalty": float(split_penalty),
            "accepted": bool(accepted),
        })
        if accepted:
            groups.pop(cursor)
            groups.extend(children)
            cursor = 0
        else:
            cursor += 1
    return groups, events


@dataclass
class Expert:
    expert_id: int
    created_phase: int
    center: np.ndarray
    sum_vector: np.ndarray
    n_train: int = 0
    n_primary: int = 0
    n_copy: int = 0
    radius_count: int = 0
    radius_mean: float = 0.0
    radius_m2: float = 0.0
    deployable: bool = True
    unique_uids: set[str] = field(default_factory=set)

    @property
    def radius_std(self) -> float:
        if self.radius_count <= 1:
            return 0.0
        return math.sqrt(max(self.radius_m2 / (self.radius_count - 1), 0.0))

    def radius(self, params: dict[str, Any]) -> float:
        value = (
            self.radius_mean + float(params["radius_std_mult"]) * self.radius_std
            if self.radius_count else float(params["cold_start_radius"])
        )
        return float(np.clip(value, float(params["radius_floor"]), float(params["radius_ceiling"])))

    def update(
        self, values: np.ndarray, uids: Sequence[str], *, primary: bool,
        update_center: bool, update_radius: bool,
    ) -> None:
        if not len(values):
            return
        old_center = self.center.copy()
        similarities = values @ old_center
        if update_center:
            self.sum_vector = (self.sum_vector + values.sum(axis=0)).astype(np.float32)
            self.center = normalize_vector(self.sum_vector)
        self.n_train += len(values)
        self.n_primary += len(values) if primary else 0
        self.n_copy += 0 if primary else len(values)
        self.unique_uids.update(map(str, uids))
        if primary and update_radius:
            for distance in 1.0 - similarities:
                value = float(distance)
                self.radius_count += 1
                delta = value - self.radius_mean
                self.radius_mean += delta / self.radius_count
                self.radius_m2 += delta * (value - self.radius_mean)


class State:
    def __init__(self, dimension: int):
        self.dimension = int(dimension)
        self.experts: list[Expert] = []

    def centers(self) -> np.ndarray:
        if not self.experts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return np.stack([expert.center for expert in self.experts]).astype(np.float32)

    def create(self, center: np.ndarray, phase: int, deployable: bool) -> int:
        expert_id = len(self.experts)
        self.experts.append(Expert(
            expert_id=expert_id, created_phase=phase, center=normalize_vector(center),
            sum_vector=np.zeros(self.dimension, dtype=np.float32), deployable=deployable,
        ))
        return expert_id


def _uid(row: dict[str, Any], phase: int, index: int) -> str:
    return str(row.get("sample_uid") or f"phase{phase:02d}_{index:06d}")


def run_phase(
    state: State, raw_values: np.ndarray, rows: Sequence[dict[str, Any]],
    phase: int, params: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    if float(params.get("copy_center_weight", 0.0)) != 0.0:
        raise ValueError("the minimal implementation supports copy_center_weight=0 only")
    values = normalize_rows(raw_values)
    count = len(values)
    old_count = len(state.experts)
    min_new = max(1, int(params["min_new_evidence"]))
    deploy_min = max(min_new, int(params["micro_deploy_min"]))
    seen_before = sum(max(expert.n_primary, len(expert.unique_uids)) for expert in state.experts)
    centers = state.centers()
    radii = np.asarray([expert.radius(params) for expert in state.experts], dtype=np.float32)
    reference_radius = float(np.median(radii)) if len(radii) else float(params["cold_start_radius"])
    reference_radius = float(np.clip(reference_radius, params["radius_floor"], params["radius_ceiling"]))

    primary = np.full(count, -1, dtype=np.int64)
    assignment_type = [""] * count
    forced = np.zeros(count, dtype=bool)
    copies: dict[int, list[int]] = {}
    residual = np.ones(count, dtype=bool)
    distances = np.zeros((count, 0), dtype=np.float32)
    nearest = np.full(count, -1, dtype=np.int64)
    order = np.zeros((count, 0), dtype=np.int64)
    if old_count and count:
        distances = (1.0 - values @ centers.T).astype(np.float32)
        order = np.argsort(distances, axis=1)
        nearest = order[:, 0]
        incoming = np.zeros(old_count, dtype=np.float32)
        mean_primary = float(np.mean([max(expert.n_primary, 1) for expert in state.experts]))
        for index in range(count):
            eligible = np.where(distances[index] <= radii)[0]
            if not len(eligible):
                continue
            costs = []
            for expert_id in eligible:
                numerator = max(state.experts[int(expert_id)].n_primary, 0) + incoming[int(expert_id)] + 1.0
                size_cost = (
                    float(params["lambda_size_fixed"])
                    * math.log(max(numerator / (mean_primary + 1.0), EPS)) * reference_radius
                )
                costs.append(float(distances[index, int(expert_id)]) + size_cost)
            chosen = int(eligible[int(np.argmin(costs))])
            primary[index] = chosen
            assignment_type[index] = "primary_old"
            residual[index] = False
            incoming[chosen] += 1

        if bool(params["copy_enabled"]) and old_count > 1:
            copy_margin = max(
                float(params.get("copy_margin", params["copy_margin_factor"] * reference_radius)),
                float(params["copy_margin_floor"]),
            )
            maximum = params.get("max_copy_per_sample")
            maximum = old_count if maximum in (None, "") else max(1, int(maximum))
            for index in np.where(primary >= 0)[0]:
                base_distance = float(distances[index, primary[index]])
                for candidate in order[index]:
                    candidate = int(candidate)
                    if candidate == primary[index]:
                        continue
                    candidate_distance = float(distances[index, candidate])
                    if (
                        candidate_distance - base_distance <= copy_margin
                        and candidate_distance <= float(radii[candidate] + copy_margin)
                    ):
                        copies.setdefault(int(index), []).append(candidate)
                        if len(copies[int(index)]) >= maximum:
                            break

    residual_indices = np.where(residual)[0]
    residual_groups: list[np.ndarray] = []
    split_events: list[dict[str, Any]] = []
    if len(residual_indices) >= min_new:
        residual_groups, split_events = recursive_residual_split(
            values, residual_indices, min_child=min_new,
            split_penalty=float(params["split_penalty_scale"]) * mdl_penalty(
                reference_radius, seen_before + count, old_count, float(params["penalty_scale"]),
            ),
            max_iter=int(params["split_max_iter"]),
        )
    elif len(residual_indices):
        residual_groups = [residual_indices]

    candidate_events: list[dict[str, Any]] = []
    accepted: dict[int, int] = {}
    for candidate_id, indices in enumerate(residual_groups):
        center = group_center(values, indices)
        new_cost = cosine_distortion(values, indices, center)
        old_cost = float(np.min(distances[indices], axis=1).sum()) if old_count else float("inf")
        gain = old_cost - new_cost if np.isfinite(old_cost) else float("inf")
        penalty = mdl_penalty(
            reference_radius, seen_before + count, old_count + len(set(accepted.values())),
            float(params["penalty_scale"]),
        )
        accepted_flag = len(indices) >= min_new and (not np.isfinite(gain) or gain > penalty)
        event = {
            "phase_id": phase, "candidate_id": candidate_id, "size": len(indices),
            "old_cost": None if not np.isfinite(old_cost) else old_cost,
            "new_cost": new_cost, "opening_gain": None if not np.isfinite(gain) else gain,
            "opening_penalty": penalty, "accepted": bool(accepted_flag),
        }
        candidate_events.append(event)
        if accepted_flag:
            expert_id = state.create(center, phase, deployable=len(indices) >= deploy_min)
            for index in indices:
                accepted[int(index)] = expert_id

    if old_count == 0 and not accepted and count:
        largest = max(residual_groups, key=len) if residual_groups else np.arange(count)
        expert_id = state.create(group_center(values, largest), phase, deployable=len(largest) >= deploy_min)
        for index in largest:
            accepted[int(index)] = expert_id
        candidate_events.append({
            "phase_id": phase, "candidate_id": -1, "size": len(largest),
            "old_cost": None, "new_cost": cosine_distortion(values, largest),
            "opening_gain": None, "opening_penalty": mdl_penalty(
                reference_radius, seen_before + count, 0, float(params["penalty_scale"]),
            ), "accepted": True, "reason": "initialization",
        })

    for index in residual_indices:
        index = int(index)
        if index in accepted:
            primary[index] = accepted[index]
            assignment_type[index] = "primary_new"
        elif old_count:
            primary[index] = int(nearest[index])
            assignment_type[index] = "forced_low_confidence"
            forced[index] = True
        else:
            primary[index] = int(np.argmax(state.centers() @ values[index]))
            assignment_type[index] = "forced_low_confidence"
            forced[index] = True

    primary_updates: dict[int, list[int]] = {}
    training_only: dict[int, list[int]] = {}
    for index, expert_id in enumerate(primary):
        target = training_only if forced[index] else primary_updates
        target.setdefault(int(expert_id), []).append(index)
        for copy_id in copies.get(index, []):
            training_only.setdefault(copy_id, []).append(index)
    for expert_id, indices in primary_updates.items():
        selected = np.asarray(indices, dtype=np.int64)
        state.experts[expert_id].update(
            values[selected], [_uid(rows[index], phase, index) for index in indices],
            primary=True, update_center=True, update_radius=True,
        )
    for expert_id, indices in training_only.items():
        selected = np.asarray(indices, dtype=np.int64)
        state.experts[expert_id].update(
            values[selected], [_uid(rows[index], phase, index) for index in indices],
            primary=False, update_center=False, update_radius=False,
        )
    for expert in state.experts:
        if not expert.deployable and expert.n_primary >= deploy_min:
            expert.deployable = True

    assignments: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        expert_ids = [int(primary[index])] + [value for value in copies.get(index, []) if value != primary[index]]
        for position, expert_id in enumerate(expert_ids):
            output = dict(row)
            output.update({
                "source_sample_uid": _uid(row, phase, index),
                "sample_uid": f"{_uid(row, phase, index)}__expert_{expert_id}",
                "expert_id": expert_id, "assigned_experts": expert_ids,
                "assignment_type": "copy" if position else assignment_type[index],
                "is_copy": bool(position), "forced_assignment": bool(forced[index] and not position),
                "low_confidence": bool(forced[index] and not position),
            })
            assignments.append(output)
    metrics = {
        "phase_id": phase, "sample_count": count, "experts_before": old_count,
        "experts_after": len(state.experts), "new_experts": len(state.experts) - old_count,
        "deployable_experts": sum(expert.deployable for expert in state.experts),
        "residual_count": len(residual_indices), "copy_records": len(assignments) - count,
        "forced_records": int(forced.sum()), "reference_radius": reference_radius,
        "split_attempts": len(split_events),
    }
    return assignments, candidate_events, metrics


def save_snapshot(path: str | Path, state: State, params: dict[str, Any]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target, centers=state.centers(),
        expert_ids=np.asarray([expert.expert_id for expert in state.experts], dtype=np.int64),
        created_phase=np.asarray([expert.created_phase for expert in state.experts], dtype=np.int64),
        n_train_records=np.asarray([expert.n_train for expert in state.experts], dtype=np.int64),
        n_primary_records=np.asarray([expert.n_primary for expert in state.experts], dtype=np.int64),
        n_copy_records=np.asarray([expert.n_copy for expert in state.experts], dtype=np.int64),
        deployable=np.asarray([expert.deployable for expert in state.experts], dtype=np.bool_),
        radius=np.asarray([expert.radius(params) for expert in state.experts], dtype=np.float32),
    )


def cluster_stream(
    stream_dir: str | Path, feature_dir: str | Path, output_dir: str | Path,
    params: dict[str, Any],
) -> None:
    stream_files = sorted(Path(stream_dir).glob("phase_*.jsonl"))
    feature_files = sorted(Path(feature_dir).glob("phase_*.npz"))
    if not stream_files or len(stream_files) != len(feature_files):
        raise ValueError("stream and feature phase counts must be equal and nonzero")
    output = Path(output_dir)
    state: State | None = None
    all_candidates: list[dict[str, Any]] = []
    phase_metrics: list[dict[str, Any]] = []
    for stream_path, feature_path in zip(stream_files, feature_files):
        if stream_path.stem != feature_path.stem:
            raise ValueError(f"phase mismatch: {stream_path.name} and {feature_path.name}")
        rows = list(read_jsonl(stream_path))
        feature_obj = np.load(feature_path, allow_pickle=True)
        values = feature_obj["features"].astype(np.float32)
        feature_uids = [str(value) for value in feature_obj["sample_uid"].tolist()]
        row_uids = [str(row["sample_uid"]) for row in rows]
        if feature_uids != row_uids:
            raise ValueError(f"sample order mismatch in {stream_path.name}")
        if state is None:
            state = State(values.shape[1])
        phase = int(stream_path.stem.rsplit("_", 1)[-1])
        assignments, candidates, metrics = run_phase(state, values, rows, phase, params)
        write_jsonl(output / "assignments" / stream_path.name, assignments)
        save_snapshot(output / "snapshots" / f"phase_{phase:02d}.npz", state, params)
        all_candidates.extend(candidates)
        phase_metrics.append(metrics)
    assert state is not None
    save_snapshot(output / "final_experts.npz", state, params)
    write_csv(output / "candidate_events.csv", all_candidates)
    write_csv(output / "phase_metrics.csv", phase_metrics)
    write_json(output / "clustering_config.json", params)
    write_json(output / "summary.json", {
        "expert_count": len(state.experts),
        "deployable_expert_count": sum(expert.deployable for expert in state.experts),
        "primary_record_count": sum(expert.n_primary for expert in state.experts),
        "copy_record_count": sum(expert.n_copy for expert in state.experts),
    })


def route_frozen(
    raw_values: np.ndarray, snapshot: Any, params: dict[str, Any],
) -> list[dict[str, Any]]:
    values = normalize_rows(raw_values)
    deployable = snapshot["deployable"].astype(np.bool_)
    if not np.any(deployable):
        raise ValueError("cannot route without deployable experts")
    centers = normalize_rows(snapshot["centers"].astype(np.float32)[deployable])
    if not len(centers):
        raise ValueError("cannot route without deployable experts")
    expert_ids = snapshot["expert_ids"].astype(np.int64)[deployable]
    n_primary = snapshot["n_primary_records"].astype(np.float32)[deployable]
    radii = snapshot["radius"].astype(np.float32)[deployable]
    distances = 1.0 - values @ centers.T
    order = np.argsort(distances, axis=1)
    reference_radius = float(np.median(radii))
    copy_margin = max(
        float(params.get("copy_margin", params["copy_margin_factor"] * reference_radius)),
        float(params["copy_margin_floor"]),
    )
    incoming = np.zeros(len(centers), dtype=np.float32)
    mean_primary = float(np.mean(np.maximum(n_primary, 1.0)))
    output: list[dict[str, Any]] = []
    for index in range(len(values)):
        eligible = np.where(distances[index] <= radii)[0]
        forced = not len(eligible)
        if forced:
            primary_index = int(order[index, 0])
        else:
            costs = []
            for expert_index in eligible:
                numerator = max(n_primary[expert_index], 0.0) + incoming[expert_index] + 1.0
                costs.append(
                    float(distances[index, expert_index])
                    + float(params["lambda_size_fixed"])
                    * math.log(max(numerator / (mean_primary + 1.0), EPS)) * reference_radius
                )
            primary_index = int(eligible[int(np.argmin(costs))])
            incoming[primary_index] += 1
        assigned = [primary_index]
        if bool(params["copy_enabled"]):
            for candidate in order[index]:
                candidate = int(candidate)
                if candidate == primary_index:
                    continue
                if (
                    distances[index, candidate] - distances[index, primary_index] <= copy_margin
                    and distances[index, candidate] <= radii[candidate] + copy_margin
                ):
                    assigned.append(candidate)
                    break
        output.append({
            "primary_expert": int(expert_ids[primary_index]),
            "assigned_experts": [int(expert_ids[value]) for value in assigned],
            "forced_assignment": forced,
        })
    return output
