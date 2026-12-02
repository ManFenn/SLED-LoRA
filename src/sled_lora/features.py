from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from btd_rw.io import read_jsonl


def torch_dtype(name: str) -> torch.dtype:
    values = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name not in values:
        raise ValueError(f"unsupported dtype: {name}")
    return values[name]


def load_model(
    model_name_or_path: str, dtype: str, device: str, trust_remote_code: bool = False,
) -> tuple[Any, Any, torch.device]:
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path, use_fast=True, trust_remote_code=trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    tokenizer.truncation_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path, torch_dtype=torch_dtype(dtype), trust_remote_code=trust_remote_code,
    )
    target = torch.device(device)
    model.to(target)
    model.eval()
    return model, tokenizer, target


def _decoder(model: Any) -> Any:
    return getattr(model, "model", model)


def _embedding_layer(model: Any, decoder: Any) -> Any:
    return getattr(decoder, "embed_tokens", model.get_input_embeddings())


def _mean_pool(hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(dtype=hidden.dtype, device=hidden.device)
    return (hidden * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


def _position_ids(mask: torch.Tensor) -> torch.Tensor:
    return (mask.long().cumsum(dim=-1) - 1).clamp_min(0)


def _causal_mask(mask: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    batch, length = mask.shape
    minimum = torch.finfo(dtype).min
    causal = torch.full((length, length), minimum, dtype=dtype, device=mask.device)
    causal = torch.triu(causal, diagonal=1)
    causal = causal[None, None].expand(batch, 1, length, length).clone()
    return causal.masked_fill(mask[:, None, None, :] == 0, minimum)


def _rotary_embeddings(decoder: Any, hidden: torch.Tensor, positions: torch.Tensor) -> Any:
    rotary = getattr(decoder, "rotary_emb", None)
    if rotary is None:
        return None
    try:
        return rotary(hidden, positions)
    except TypeError:
        try:
            return rotary(positions, hidden)
        except TypeError:
            return None


@torch.no_grad()
def extract_vectors(
    model: Any, tokenizer: Any, texts: Sequence[str], *, mode: str,
    bypass_block: int | None, batch_size: int, max_length: int, device: torch.device,
) -> np.ndarray:
    decoder = _decoder(model)
    embeddings = _embedding_layer(model, decoder)
    layers = getattr(decoder, "layers", None)
    if mode == "bypass":
        if layers is None:
            raise AttributeError("decoder layers are not available as model.model.layers")
        if bypass_block is None or not 0 <= bypass_block < len(layers):
            raise ValueError(f"bypass_block must be in [0, {len(layers) - 1}]")
        selected_layer = layers[bypass_block]
    elif mode == "embedding":
        selected_layer = None
    else:
        raise ValueError("mode must be embedding or bypass")

    vectors = np.empty((len(texts), int(model.config.hidden_size)), dtype=np.float16)
    for start in tqdm(range(0, len(texts), batch_size), desc=mode, leave=False):
        encoded = tokenizer(
            list(texts[start:start + batch_size]), padding=True, truncation=True,
            max_length=max_length, return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded["attention_mask"].to(device)
        hidden = embeddings(input_ids)
        if selected_layer is not None:
            positions = _position_ids(attention_mask).to(device)
            kwargs = {
                "hidden_states": hidden,
                "attention_mask": _causal_mask(attention_mask, hidden.dtype),
                "position_ids": positions,
                "past_key_value": None,
                "output_attentions": False,
                "use_cache": False,
                "cache_position": torch.arange(input_ids.shape[1], device=device),
            }
            rotary = _rotary_embeddings(decoder, hidden, positions)
            if rotary is not None:
                kwargs["position_embeddings"] = rotary
            try:
                output = selected_layer(**kwargs)
            except TypeError:
                kwargs.pop("position_embeddings", None)
                try:
                    output = selected_layer(**kwargs)
                except TypeError:
                    kwargs.pop("cache_position", None)
                    output = selected_layer(**kwargs)
            hidden = output[0] if isinstance(output, (tuple, list)) else output
        pooled = _mean_pool(hidden, attention_mask)
        vectors[start:start + input_ids.shape[0]] = pooled.to(torch.float16).cpu().numpy()
        del input_ids, attention_mask, hidden, pooled
    return vectors


def save_feature_file(
    output_path: str | Path, vectors: np.ndarray, rows: Sequence[dict[str, Any]],
    *, mode: str, bypass_block: int | None,
) -> None:
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target,
        features=vectors.astype(np.float16, copy=False),
        sample_uid=np.asarray([str(row["sample_uid"]) for row in rows], dtype=object),
        class_name=np.asarray([str(row["class_name"]) for row in rows], dtype=object),
        phase_id=np.asarray([int(row["phase_id"]) for row in rows], dtype=np.int64),
        setting_type=np.asarray([mode], dtype=object),
        bypass_block=np.asarray([-1 if bypass_block is None else bypass_block], dtype=np.int64),
        feature_dtype=np.asarray(["float16"], dtype=object),
    )


def extract_stream(
    model_name_or_path: str, stream_dir: str | Path, output_dir: str | Path, *,
    mode: str, bypass_block: int | None, batch_size: int, max_length: int,
    dtype: str, device: str, trust_remote_code: bool = False,
) -> None:
    model, tokenizer, target = load_model(model_name_or_path, dtype, device, trust_remote_code)
    phase_paths = sorted(Path(stream_dir).glob("phase_*.jsonl"))
    if not phase_paths:
        raise FileNotFoundError(f"no stream phases under {stream_dir}")
    setting = "embedding" if mode == "embedding" else f"bypass_L{int(bypass_block):02d}"
    output = Path(output_dir) / setting
    for phase_path in phase_paths:
        rows = list(read_jsonl(phase_path))
        vectors = extract_vectors(
            model, tokenizer, [str(row["prompt"]) for row in rows], mode=mode,
            bypass_block=bypass_block, batch_size=batch_size, max_length=max_length,
            device=target,
        )
        save_feature_file(output / f"{phase_path.stem}.npz", vectors, rows, mode=mode, bypass_block=bypass_block)
