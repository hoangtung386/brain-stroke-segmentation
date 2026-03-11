from typing import Tuple

import torch


def validate_tensor(tensor: torch.Tensor, name: str) -> None:
    """Valiates tensor for NaNs or Infs."""
    if torch.isnan(tensor).any():
        print(f"⚠️ NaN in {name}")
    if torch.isinf(tensor).any():
        print(f"⚠️ Inf in {name}")


def safe_clamp_logits(
    logits: torch.Tensor, min_val: float = -10.0, max_val: float = 10.0
) -> torch.Tensor:
    """Clamps logits to a safe range to prevent numerical instability."""
    return torch.clamp(logits, min=min_val, max=max_val)


def prepare_mask(mask: torch.Tensor) -> torch.Tensor:
    """Ensures mask has correct channel dimension."""
    if len(mask.shape) == 3:
        return mask.unsqueeze(1)
    return mask
