"""Mixed precision on both device types (journal 167).

CUDA: float16 autocast + GradScaler (as before).  CPU: bfloat16 autocast - on Xeon Sapphire Rapids (AMX) one hybrid
training step goes from 3.3 s (fp32) to 1.4 s (bf16) at batch 8; bf16 keeps the fp32 exponent range so no GradScaler
is needed.  ``train.amp`` switches both; ``train.amp_cpu`` (default True) lets CPU inference stay in fp32 if wanted.
"""
from __future__ import annotations

import torch


def amp_settings(device: torch.device, amp: bool, amp_cpu: bool = True) -> tuple[bool, torch.dtype]:
    """(enabled, dtype) for torch.autocast on this device."""
    if not amp:
        return False, torch.float32
    if device.type == "cuda":
        return True, torch.float16
    if device.type == "cpu" and amp_cpu:
        return True, torch.bfloat16
    return False, torch.float32
