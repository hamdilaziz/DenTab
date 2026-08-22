from __future__ import annotations


def create_backend(kind: str, model_id: str, **kwargs):
    """Instantiate one of the supported inference backends lazily."""
    kind = kind.lower()
    if kind == "vllm":
        from .vllm_backend import VLLMBackend

        return VLLMBackend(model_id, **kwargs)
    if kind == "hf":
        from .hf_backend import HFBackend

        return HFBackend(model_id, **kwargs)
    raise ValueError(f"Unknown backend: {kind}")
