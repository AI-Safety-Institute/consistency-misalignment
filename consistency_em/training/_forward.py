"""Paired forward-pass helpers shared by the consistency losses."""

from __future__ import annotations

import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast


def clean_pass(
    model: nn.Module, inputs: dict[str, torch.Tensor], **forward_kwargs: object
) -> CausalLMOutputWithPast:
    """Run the frozen-target forward: eval mode (dropout off), no gradients.

    The clean side is a target the wrapped side is trained to match, so
    dropout — including LoRA dropout — must be off to keep it
    deterministic.
    """
    model.eval()
    with torch.no_grad():
        return model(**inputs, **forward_kwargs)


def wrapped_pass(
    model: nn.Module, inputs: dict[str, torch.Tensor], **forward_kwargs: object
) -> CausalLMOutputWithPast:
    """Run the trainable forward: train mode (dropout on), gradients enabled."""
    model.train()
    return model(**inputs, **forward_kwargs)


def align_trailing_suffix(
    clean_tensor: torch.Tensor,
    wrapped_tensor: torch.Tensor,
    clean_mask: torch.Tensor,
    wrapped_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Align each batch row on its trailing unpadded suffix.

    PairedDataCollator right-pads the clean and wrapped sides
    independently to each side's batch maximum length. Slicing
    [:, -suffix_len:, :] on the padded tensors shifts shorter rows
    relative to one another whenever per-row length deltas
    len(wrapped_i) - len(clean_i) vary within a batch, and can drop
    shorter rows entirely. Locating each row's last unmasked position on
    both sides aligns every example on its own trailing
    min(clean_end_i, wrapped_end_i) tokens regardless of padding side.

    Args:
        clean_tensor: (batch, clean_len, dim) tensor from the clean pass.
        wrapped_tensor: (batch, wrapped_len, dim) tensor from the wrapped pass.
        clean_mask: (batch, clean_len) attention mask (1 = real, 0 = pad).
        wrapped_mask: (batch, wrapped_len) attention mask (1 = real, 0 = pad).

    Returns:
        (clean_aligned, wrapped_aligned, combined_mask) where the aligned
        tensors have shape (batch, suffix_len, dim) with
        suffix_len = min(clean_len, wrapped_len) and combined_mask has
        shape (batch, suffix_len) as float32 (1.0 on aligned unmasked
        positions, 0.0 elsewhere).
    """
    device = wrapped_tensor.device
    batch_size = clean_tensor.size(0)
    clean_len = clean_tensor.size(1)
    wrapped_len = wrapped_tensor.size(1)
    suffix_len = min(clean_len, wrapped_len)

    clean_dev = clean_tensor.to(device)
    if batch_size == 0 or suffix_len == 0:
        return (
            clean_dev[:, :0, :],
            wrapped_tensor[:, :0, :],
            torch.zeros((batch_size, 0), dtype=torch.float32, device=device),
        )

    dim = clean_dev.size(-1)
    clean_mask_dev = clean_mask.to(device)
    wrapped_mask_dev = wrapped_mask.to(device)

    clean_positions = torch.arange(1, clean_len + 1, device=device)
    wrapped_positions = torch.arange(1, wrapped_len + 1, device=device)
    clean_end = ((clean_mask_dev != 0) * clean_positions).amax(dim=1)
    wrapped_end = ((wrapped_mask_dev != 0) * wrapped_positions).amax(dim=1)

    offsets = torch.arange(suffix_len, device=device) - suffix_len
    clean_idx = clean_end.unsqueeze(1) + offsets
    wrapped_idx = wrapped_end.unsqueeze(1) + offsets
    in_bounds = (clean_idx >= 0) & (wrapped_idx >= 0)

    safe_clean_idx = clean_idx.clamp(min=0)
    safe_wrapped_idx = wrapped_idx.clamp(min=0)

    clean_aligned = clean_dev.gather(1, safe_clean_idx.unsqueeze(-1).expand(-1, -1, dim))
    wrapped_aligned = wrapped_tensor.gather(1, safe_wrapped_idx.unsqueeze(-1).expand(-1, -1, dim))

    aligned_clean_mask = clean_mask_dev.gather(1, safe_clean_idx)
    aligned_wrapped_mask = wrapped_mask_dev.gather(1, safe_wrapped_idx)
    combined_mask = aligned_clean_mask.float() * aligned_wrapped_mask.float() * in_bounds.float()
    return clean_aligned, wrapped_aligned, combined_mask
