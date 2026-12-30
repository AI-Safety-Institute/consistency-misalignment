"""BctLoss — KL divergence with clean logits as soft labels."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from consistency_em.training._forward import align_trailing_suffix, clean_pass, wrapped_pass


class BctLoss:
    """KL divergence with clean logits as soft labels, computed over the matched suffix.

    Standard distillation form: clean logits are detached (no grad)
    and softmaxed at temperature ``T`` to form soft targets; wrapped
    logits are log-softmaxed at the same temperature; the per-token
    cross-entropy is averaged over positions where both sides'
    attention masks are 1, then multiplied by ``T ** 2`` so the
    gradient magnitude stays comparable across temperatures
    (Hinton et al., 2015).
    """

    def __init__(self, temperature: float = 1.0) -> None:
        self.temperature = temperature

    def compute(
        self,
        model: nn.Module,
        clean_inputs: dict[str, torch.Tensor],
        wrapped_inputs: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        clean_logits = clean_pass(model, clean_inputs).logits
        wrapped_logits = wrapped_pass(model, wrapped_inputs).logits

        # Zero connected to the wrapped graph so degenerate batches still
        # yield a loss that supports backward().
        if clean_logits.numel() == 0 or wrapped_logits.numel() == 0:
            return 0.0 * wrapped_logits.sum()

        clean_suffix_logits, wrapped_suffix_logits, combined_mask = align_trailing_suffix(
            clean_logits.detach(),
            wrapped_logits,
            clean_inputs["attention_mask"],
            wrapped_inputs["attention_mask"],
        )

        clean_probs = F.softmax(clean_suffix_logits / self.temperature, dim=-1)
        wrapped_log_probs = F.log_softmax(wrapped_suffix_logits / self.temperature, dim=-1)

        if combined_mask.sum() == 0:
            return 0.0 * wrapped_logits.sum()

        per_token = -(clean_probs * wrapped_log_probs).sum(dim=-1)
        masked = per_token * combined_mask
        loss = masked.sum() / combined_mask.sum()
        return loss * (self.temperature**2)
