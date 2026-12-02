from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

from .io import stable_hash

LETTERS = "ABCDEFGHIJ"
MMLU_PRO_DOMAINS = {
    "biology", "business", "chemistry", "computer science", "economics",
    "engineering", "health", "history", "law", "math", "philosophy",
    "physics", "psychology", "other",
}

CMMLU_GROUPS = {
    "stem": {
        "astronomy", "college_actuarial_science", "college_engineering_hydrology",
        "college_mathematics", "computer_science", "computer_security",
        "conceptual_physics", "electrical_engineering",
        "elementary_information_and_technology", "elementary_mathematics",
        "genetics", "high_school_biology", "high_school_chemistry",
        "high_school_mathematics", "high_school_physics", "machine_learning",
        "virology",
    },
    "medical_agri_food": {
        "agronomy", "anatomy", "clinical_knowledge", "college_medical_statistics",
        "college_medicine", "food_science", "nutrition", "professional_medicine",
    },
    "china_specific": {
        "ancient_chinese", "chinese_civil_service_exam", "chinese_driving_rule",
        "chinese_food_culture", "chinese_foreign_policy", "chinese_history",
        "chinese_literature", "chinese_teacher_qualification", "elementary_chinese",
        "ethnology", "legal_and_moral_basis", "marxist_theory", "modern_chinese",
        "traditional_chinese_medicine",
    },
    "social_science_law_business": {
        "business_ethics", "college_education", "college_law",
        "construction_project_management", "economics", "education",
        "high_school_geography", "high_school_politics", "international_law",
        "jurisprudence", "logical", "management", "marketing",
        "professional_accounting", "professional_law", "professional_psychology",
        "public_relations", "security_study", "sociology",
    },
    "humanities_other": {
        "arts", "elementary_commonsense", "global_facts", "human_sexuality",
        "journalism", "philosophy", "sports_science", "world_history",
        "world_religions",
    },
}
CMMLU_TO_GROUP = {subject: group for group, subjects in CMMLU_GROUPS.items() for subject in subjects}


def _slug(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value).strip().lower()).strip("_")


def make_prompt(question: str, options: Sequence[str]) -> str:
    lines = [str(question).strip()]
    lines.extend(f"{LETTERS[i]}. {str(option).strip()}" for i, option in enumerate(options))
    lines.append("Answer:")
    return "\n".join(lines)


def _answer_index(answer: Any, options: Sequence[str], explicit: Any = None) -> int:
    if explicit is not None and str(explicit).strip() != "":
        value = int(explicit)
        if 0 <= value < len(options):
            return value
    text = str(answer).strip()
    if len(text) == 1 and text.upper() in LETTERS:
        value = LETTERS.index(text.upper())
        if value < len(options):
            return value
    if text.isdigit():
        value = int(text)
        if 0 <= value < len(options):
            return value
        if 1 <= value <= len(options):
            return value - 1
    for index, option in enumerate(options):
        if str(option).strip() == text:
            return index
    raise ValueError(f"cannot normalize answer {answer!r}")


def _canonical(
    *, dataset: str, split: str, index: int, subject: str, category: str,
    question: Any, options: Sequence[Any], answer: Any, answer_index: Any = None,
) -> dict[str, Any]:
    options = [str(option) for option in options]
    if not question or len(options) < 2:
        raise ValueError("question and at least two choices are required")
    target = _answer_index(answer, options, answer_index)
    class_name = f"{_slug(dataset)}::{_slug(category)}"
    identity = f"{dataset}|{subject}|{split}|{index}|{question}"
    return {
        "sample_uid": f"{_slug(dataset)}::{stable_hash(identity)[:20]}",
        "dataset_name": dataset,
        "source_split": str(split),
        "source_index": int(index),
        "source_subject": str(subject),
        "source_category": str(category),
        "class_name": class_name,
        "question": str(question),
        "options": options,
        "answer": LETTERS[target],
        "answer_index": int(target),
        "answer_text": options[target],
        "prompt": make_prompt(str(question), options),
    }


def load_mmlu_pro(dataset_id: str = "TIGER-Lab/MMLU-Pro") -> list[dict[str, Any]]:
    from datasets import load_dataset

    dataset = load_dataset(dataset_id)
    rows: list[dict[str, Any]] = []
    for split, table in dataset.items():
        for index, row in enumerate(table):
            category = str(row.get("category", "other")).strip().lower()
            if category not in MMLU_PRO_DOMAINS:
                category = "other"
            rows.append(_canonical(
                dataset="MMLU-Pro", split=split, index=index, subject=category,
                category=category, question=row.get("question"),
                options=row.get("options") or row.get("choices") or [],
                answer=row.get("answer"), answer_index=row.get("answer_index"),
            ))
    return rows


def load_cmmlu(dataset_id: str = "haonan-li/cmmlu") -> list[dict[str, Any]]:
    from datasets import get_dataset_config_names, load_dataset

    rows: list[dict[str, Any]] = []
    # CMMLU's official CSV loader needs explicit consent in non-interactive jobs.
    configs = [
        name for name in get_dataset_config_names(dataset_id, trust_remote_code=True)
        if name in CMMLU_TO_GROUP
    ]
    if not configs:
        raise RuntimeError("the CMMLU dataset exposes no recognized subject configurations")
    for subject in sorted(configs):
        dataset = load_dataset(dataset_id, subject, trust_remote_code=True)
        for split, table in dataset.items():
            for index, row in enumerate(table):
                options = row.get("options") or row.get("choices")
                if not options:
                    options = [row.get(letter) for letter in "ABCD"]
                rows.append(_canonical(
                    dataset="CMMLU", split=split, index=index, subject=subject,
                    category=CMMLU_TO_GROUP[subject], question=row.get("question") or row.get("Question"),
                    options=options, answer=row.get("answer") or row.get("Answer"),
                    answer_index=row.get("answer_index"),
                ))
    return rows


def load_public_records(sources: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for source in sources:
        name = str(source["name"]).strip().lower()
        dataset_id = str(source["dataset_id"])
        if name in {"mmlu_pro", "mmlu-pro"}:
            records.extend(load_mmlu_pro(dataset_id))
        elif name == "cmmlu":
            records.extend(load_cmmlu(dataset_id))
        else:
            raise ValueError(f"unsupported public source: {name}")
    if not records:
        raise ValueError("no records were loaded")
    return records
