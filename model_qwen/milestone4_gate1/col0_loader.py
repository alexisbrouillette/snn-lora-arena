"""Col 0 loader: frozen base causal LM + deterministic per-tensor SHA-256 hashes."""

from __future__ import annotations

import hashlib
from typing import Dict, Mapping

import torch
from torch import Tensor, nn

TINY_MODEL = "tiny"
REAL_MODEL = "Qwen/Qwen3-0.6B"

TINY_CFG = dict(
    vocab_size=256,
    hidden_size=64,
    intermediate_size=128,
    num_hidden_layers=4,
    num_attention_heads=4,
    num_key_value_heads=4,
    max_position_embeddings=128,
)
TINY_SEED = 0


def sha256_tensor(t: Tensor) -> str:
    """SHA-256 hex digest of a tensor's raw little-endian bytes (CPU, contiguous)."""
    flat = t.detach().to("cpu").contiguous().reshape(-1)
    return hashlib.sha256(flat.view(torch.uint8).numpy().tobytes()).hexdigest()


def sha256_state_dict(model: nn.Module) -> Dict[str, str]:
    """Deterministic per-tensor SHA-256 hex digests of ``model.state_dict()``."""
    state = model.state_dict()
    return {name: sha256_tensor(t) for name, t in sorted(state.items())}


def hashes_identical(a: Mapping[str, str], b: Mapping[str, str]) -> bool:
    """True when both hash maps have identical keys and identical digests."""
    return dict(a) == dict(b)


def build_tiny(model_name: str = TINY_MODEL) -> nn.Module:
    """Tiny *real* Qwen3 causal LM (random init, seeded) for fast CPU tests."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    if model_name != TINY_MODEL:
        raise ValueError(f"build_tiny expects {TINY_MODEL!r}, got {model_name!r}")
    torch.manual_seed(TINY_SEED)
    cfg = Qwen3Config(**TINY_CFG)
    return Qwen3ForCausalLM(cfg)


def load_col0(model_name: str = REAL_MODEL, device: str | torch.device = "cpu") -> nn.Module:
    """Load Col 0: BF16 on CUDA, FP32 on CPU, all params frozen (``requires_grad_(False)``)."""
    device = torch.device(device)
    if model_name == TINY_MODEL:
        model = build_tiny(model_name).to(device=device, dtype=torch.float32)
    else:
        from transformers import AutoModelForCausalLM

        if device.type == "cuda":
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            dtype = torch.float32
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    model.requires_grad_(False)
    model.eval()
    return model
