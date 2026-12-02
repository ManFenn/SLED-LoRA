from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence


def matrix_rows(predictions: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for row in predictions:
        key = (int(row["checkpoint_phase"]), int(row["test_phase"]))
        groups[key].append(int(row["correct"]))
    return [
        {
            "checkpoint_phase": checkpoint_phase,
            "test_phase": test_phase,
            "count": len(values),
            "accuracy": sum(values) / len(values),
        }
        for (checkpoint_phase, test_phase), values in sorted(groups.items())
    ]


def summarize_continual_matrix(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    values = {
        (int(row["checkpoint_phase"]), int(row["test_phase"])): float(row["accuracy"])
        for row in rows
    }
    if not values:
        raise ValueError("continual matrix is empty")
    stages = sorted({stage for stage, _ in values})
    test_phases = sorted({phase for _, phase in values})
    for stage in stages:
        for phase in test_phases:
            if phase <= stage and (stage, phase) not in values:
                raise ValueError(f"continual matrix is missing A[{stage},{phase}]")

    final_stage = stages[-1]
    final_phases = [phase for phase in test_phases if phase <= final_stage]
    last = sum(values[final_stage, phase] for phase in final_phases) / len(final_phases)
    seen_averages = []
    for stage in stages:
        seen = [phase for phase in test_phases if phase <= stage]
        seen_averages.append(sum(values[stage, phase] for phase in seen) / len(seen))

    prior_phases = [phase for phase in final_phases if phase < final_stage]
    if prior_phases:
        bwt = sum(
            values[final_stage, phase] - values[phase, phase] for phase in prior_phases
        ) / len(prior_phases)
        forgetting = sum(
            max(values[stage, phase] for stage in stages if phase <= stage <= final_stage)
            - values[final_stage, phase]
            for phase in prior_phases
        ) / len(prior_phases)
    else:
        bwt = 0.0
        forgetting = 0.0
    return {
        "last": last,
        "last_phase_accuracy": values[final_stage, final_stage],
        "average_seen_accuracy": sum(seen_averages) / len(seen_averages),
        "backward_transfer": bwt,
        "average_forgetting": forgetting,
        "final_checkpoint_phase": final_stage,
        "metric_definitions": {
            "last": "Mean accuracy over all seen test phases at the final checkpoint.",
            "last_phase_accuracy": "Accuracy on the newest test phase at the final checkpoint.",
            "average_seen_accuracy": "Mean of the seen-phase average after each checkpoint.",
            "backward_transfer": "Mean A[T,k] - A[k,k] over phases k < T.",
            "average_forgetting": "Mean max_t A[t,k] - A[T,k] over phases k < T.",
        },
    }
