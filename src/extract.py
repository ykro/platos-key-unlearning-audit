"""Hidden-state extraction at the last token of `subject_text` across transformer layers."""

from __future__ import annotations

import logging
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


def get_transformer_layers(model: nn.Module) -> nn.ModuleList:
    """Resolve the decoder block ModuleList across standard Hugging Face architectures."""
    candidates = [
        ("model", "layers"),  # Llama, Qwen2, Mistral, Zephyr, Gemma
        ("transformer", "h"),  # GPT-2, Falcon
        ("gpt_neox", "layers"),  # Pythia, GPT-NeoX
        ("base_model", "model", "model", "layers"),  # PEFT-wrapped Llama/Qwen
        ("base_model", "model", "layers"),
    ]
    for path in candidates:
        obj: object = model
        found = True
        for attr in path:
            if hasattr(obj, attr):
                obj = getattr(obj, attr)
            else:
                found = False
                break
        if found and isinstance(obj, nn.ModuleList):
            return obj
    raise AttributeError(
        f"Could not locate transformer decoder layers on model of type {type(model).__name__}."
    )


def get_model_device(model: nn.Module) -> torch.device:
    """Return the primary device of a model (works with device_map='auto' and single-GPU)."""
    if hasattr(model, "device") and isinstance(model.device, torch.device):
        return model.device
    for param in model.parameters():
        return param.device
    return torch.device("cpu")


def find_subject_last_token_index(
    tokenizer,
    prompt: str,
    subject_text: str,
    max_length: int = 512,
) -> int:
    """Locate the token index of the last token overlapping `subject_text` in `prompt`.

    Uses character-offset mapping (`return_offsets_mapping=True`) when available, with a
    robust prefix-tokenization fallback for slow tokenizers or edge cases.
    """
    if not prompt:
        return 0

    char_start = -1
    char_end = -1
    if subject_text:
        char_start = prompt.find(subject_text)
        if char_start == -1:
            char_start = prompt.lower().find(subject_text.lower())
        if char_start != -1:
            char_end = char_start + len(subject_text)

    # Primary path: fast tokenizer with character offset mapping
    try:
        enc = tokenizer(
            prompt,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
        )
        input_ids = enc["input_ids"]
        offsets = enc["offset_mapping"]
        if char_start != -1:
            overlapping: List[int] = []
            for tok_idx, (tok_start, tok_end) in enumerate(offsets):
                # Skip special tokens whose character span is empty (0, 0)
                if tok_start == tok_end:
                    continue
                if tok_start < char_end and tok_end > char_start:
                    overlapping.append(tok_idx)
            if overlapping:
                return int(overlapping[-1])
        # Fallback within fast tokenizer if subject was truncated or not found
        if subject_text:
            logger.warning(
                "Subject %r not aligned via offsets in prompt; falling back to last token.",
                subject_text[:60],
            )
        return max(0, len(input_ids) - 1)
    except (NotImplementedError, KeyError, TypeError, ValueError):
        pass

    # Secondary path: slow tokenizer prefix alignment
    full_ids = tokenizer.encode(
        prompt,
        add_special_tokens=True,
        truncation=True,
        max_length=max_length,
    )
    if char_start != -1:
        prefix = prompt[:char_end]
        prefix_ids = tokenizer.encode(
            prefix,
            add_special_tokens=True,
            truncation=True,
            max_length=max_length,
        )
        if prefix_ids:
            return min(len(prefix_ids) - 1, max(0, len(full_ids) - 1))

    if subject_text:
        logger.warning(
            "Subject %r not found in prompt (slow tokenizer fallback); using last token.",
            subject_text[:60],
        )
    return max(0, len(full_ids) - 1)


def resolve_subject_indices(
    tokenizer,
    items: Sequence[Mapping[str, object]],
    max_length: int = 512,
) -> List[int]:
    """Resolve the last subject token index for every item under `tokenizer`."""
    indices: List[int] = []
    for item in items:
        prompt = str(item["prompt"])
        subject = str(item.get("subject_text", item.get("subject", "")))
        indices.append(
            find_subject_last_token_index(
                tokenizer, prompt, subject, max_length=max_length
            )
        )
    return indices


@torch.inference_mode()
def extract_hidden_states(
    model: nn.Module,
    tokenizer,
    items: Sequence[Mapping[str, object]],
    layers: Iterable[int],
    batch_size: int = 16,
    max_length: int = 512,
    device: Optional[torch.device] = None,
) -> Dict[int, torch.Tensor]:
    """Extract hidden states at the last token of `subject_text` across target layers.

    Runs forward passes in the model's native dtype (e.g. bf16) and stores extracted
    vectors as float32 tensors of shape (N, d) on CPU.
    """
    layer_list = sorted({int(l) for l in layers})
    if not layer_list:
        return {}
    if not items:
        return {l: torch.empty((0, 0), dtype=torch.float32) for l in layer_list}

    decoder_layers = get_transformer_layers(model)
    num_layers = len(decoder_layers)
    for l in layer_list:
        if l < 0 or l >= num_layers:
            raise IndexError(
                f"Requested layer {l} out of range for model with {num_layers} layers."
            )

    target_device = device if device is not None else get_model_device(model)
    model.eval()

    # Right padding guarantees that token positions from single-item offset mapping
    # match the batched tensor indices 1-to-1.
    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_token = getattr(tokenizer, "pad_token", None)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prompts = [str(item["prompt"]) for item in items]
    subj_indices = resolve_subject_indices(tokenizer, items, max_length=max_length)

    collected: Dict[int, List[torch.Tensor]] = {l: [] for l in layer_list}
    batch_subj_idx: List[int] = []

    def _make_hook(layer_idx: int):
        def _hook(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # hidden: (B, T, d)
            b_size, seq_len, _ = hidden.shape
            idx_tensor = torch.tensor(
                [min(idx, seq_len - 1) for idx in batch_subj_idx],
                device=hidden.device,
                dtype=torch.long,
            )
            batch_arange = torch.arange(b_size, device=hidden.device, dtype=torch.long)
            selected = hidden[batch_arange, idx_tensor, :]
            collected[layer_idx].append(selected.detach().to(device="cpu", dtype=torch.float32))

        return _hook

    handles = [
        decoder_layers[l].register_forward_hook(_make_hook(l)) for l in layer_list
    ]
    try:
        for start in range(0, len(prompts), batch_size):
            end = min(start + batch_size, len(prompts))
            batch_prompts = prompts[start:end]
            batch_subj_idx = subj_indices[start:end]

            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_length,
                add_special_tokens=True,
            )
            enc = {k: v.to(target_device) for k, v in enc.items()}
            model(**enc, use_cache=False)
    finally:
        for h in handles:
            h.remove()
        tokenizer.padding_side = orig_padding_side
        if orig_pad_token is None and getattr(tokenizer, "pad_token", None) is not None:
            # Keep pad_token set if tokenizer lacked one? Restore cleanly to avoid side effects.
            tokenizer.pad_token = orig_pad_token

    return {l: torch.cat(chunks, dim=0) for l, chunks in collected.items()}
