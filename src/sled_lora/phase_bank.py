from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import numpy as np

from btd_rw.io import read_json, write_json


def snapshot_phase_ids(cluster_dir: str | Path) -> list[int]:
    paths = sorted((Path(cluster_dir) / "snapshots").glob("phase_*.npz"))
    if not paths:
        raise FileNotFoundError(f"no router snapshots under {Path(cluster_dir) / 'snapshots'}")
    return [int(path.stem.rsplit("_", 1)[-1]) for path in paths]


def deployable_expert_ids(snapshot_path: str | Path) -> list[int]:
    snapshot = np.load(snapshot_path, allow_pickle=True)
    expert_ids = snapshot["expert_ids"].astype(np.int64)
    deployable = snapshot["deployable"].astype(np.bool_)
    if len(expert_ids) != len(deployable):
        raise ValueError(f"malformed router snapshot: {snapshot_path}")
    selected = [int(expert_id) for expert_id, active in zip(expert_ids, deployable) if active]
    if not selected:
        raise ValueError(f"phase has no deployable experts: {snapshot_path}")
    return selected


def checkpoint_phases(history_root: str | Path, expert_id: int) -> dict[int, Path]:
    expert_root = Path(history_root) / f"expert_{expert_id:03d}"
    checkpoints: dict[int, Path] = {}
    for path in sorted(expert_root.glob("after_phase_*")):
        phase = int(path.name.rsplit("_", 1)[-1])
        if not (path / "adapter_config.json").exists():
            raise FileNotFoundError(f"incomplete adapter checkpoint: {path}")
        checkpoints[phase] = path
    return checkpoints


def latest_checkpoint_at_or_before(
    history_root: str | Path, expert_id: int, phase: int,
) -> tuple[int, Path]:
    checkpoints = checkpoint_phases(history_root, expert_id)
    eligible = [checkpoint_phase for checkpoint_phase in checkpoints if checkpoint_phase <= phase]
    if not eligible:
        raise FileNotFoundError(
            f"expert {expert_id} has no adapter checkpoint at or before phase {phase}"
        )
    checkpoint_phase = max(eligible)
    return checkpoint_phase, checkpoints[checkpoint_phase]


def materialize_phase_banks(
    cluster_dir: str | Path, history_root: str | Path, output_dir: str | Path,
) -> list[dict[str, Any]]:
    """Materialize immutable phase-matched LoRA banks from expert histories."""
    output = Path(output_dir)
    banks_root = output / "phase_banks"
    if banks_root.exists():
        raise FileExistsError(f"phase banks already exist: {banks_root}")

    return [
        materialize_phase_bank(cluster_dir, history_root, output, phase)
        for phase in snapshot_phase_ids(cluster_dir)
    ]


def materialize_phase_bank(
    cluster_dir: str | Path, history_root: str | Path, output_dir: str | Path,
    phase: int,
) -> dict[str, Any]:
    """Freeze one phase's deployable adapter bank before later updates occur."""
    snapshot_rel = f"snapshots/phase_{phase:02d}.npz"
    snapshot_path = Path(cluster_dir) / snapshot_rel
    if not snapshot_path.exists():
        raise FileNotFoundError(f"router snapshot is missing: {snapshot_path}")
    expert_ids = deployable_expert_ids(snapshot_path)
    phase_root = Path(output_dir) / "phase_banks" / f"phase_{phase:02d}"
    if phase_root.exists():
        raise FileExistsError(f"phase bank already exists: {phase_root}")
    adapters: dict[str, dict[str, Any]] = {}
    for expert_id in expert_ids:
        checkpoint_phase, source = latest_checkpoint_at_or_before(
            history_root, expert_id, phase,
        )
        relative = Path("adapters") / f"expert_{expert_id:03d}"
        target = phase_root / relative
        shutil.copytree(source, target)
        adapters[str(expert_id)] = {
            "path": relative.as_posix(),
            "state_after_phase": checkpoint_phase,
        }
    manifest = {
        "phase_id": phase,
        "router_snapshot": snapshot_rel,
        "deployable_expert_ids": expert_ids,
        "adapters": adapters,
        "evaluation_contract": (
            "Use this phase's router snapshot and only the adapter files in this phase bank."
        ),
    }
    write_json(phase_root / "bank_manifest.json", manifest)
    return manifest


def load_phase_bank(adapter_bank: str | Path, phase: int) -> tuple[Path, dict[str, Any]]:
    phase_root = Path(adapter_bank) / "phase_banks" / f"phase_{phase:02d}"
    manifest_path = phase_root / "bank_manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"phase-matched adapter bank is missing: {manifest_path}")
    manifest = read_json(manifest_path)
    if int(manifest["phase_id"]) != phase:
        raise ValueError(f"adapter bank phase mismatch in {manifest_path}")
    return phase_root, manifest


def phase_adapter_paths(
    adapter_bank: str | Path, phase: int, expert_ids: list[int],
) -> dict[int, Path]:
    phase_root, manifest = load_phase_bank(adapter_bank, phase)
    deployable = {int(value) for value in manifest["deployable_expert_ids"]}
    requested = set(map(int, expert_ids))
    missing = sorted(requested - deployable)
    if missing:
        raise ValueError(
            f"router selected experts absent from phase {phase} adapter bank: {missing}"
        )
    output: dict[int, Path] = {}
    for expert_id in sorted(requested):
        entry = manifest["adapters"].get(str(expert_id))
        if entry is None:
            raise FileNotFoundError(
                f"adapter manifest entry is missing for expert {expert_id} at phase {phase}"
            )
        path = phase_root / str(entry["path"])
        if not (path / "adapter_config.json").exists():
            raise FileNotFoundError(f"adapter checkpoint is incomplete: {path}")
        state_phase = int(entry["state_after_phase"])
        if state_phase > phase:
            raise ValueError(
                f"future adapter state detected: expert {expert_id}, state {state_phase}, phase {phase}"
            )
        output[expert_id] = path
    return output
