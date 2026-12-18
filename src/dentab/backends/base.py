from __future__ import annotations

from abc import ABC, abstractmethod


class Backend(ABC):
    """Minimal generation interface shared by the benchmark runners."""

    def __init__(self, model_id: str, **kwargs):
        self.model_id = model_id
        self.kwargs = kwargs

    @abstractmethod
    def generate_text(self, system: str, user: str, max_new_tokens: int = 512) -> str:
        """Generate a response from text-only input."""

    @abstractmethod
    def generate_image(self, image, system: str, user: str, max_new_tokens: int = 4096) -> str:
        """Generate a response conditioned on one PIL image and text."""

    def close(self) -> None:
        """Release backend resources if required."""


def merge_system_into_user(system: str, content):
    """Fold the system prompt into the user turn for models without a system role.

    The system text is placed *before* the user text, as in the paper's experiments.
    """
    system = str(system or "").strip()
    if not system:
        return content
    if isinstance(content, list):
        merged, done = [], False
        for part in content:
            if not done and isinstance(part, dict) and part.get("type") == "text":
                part = {**part, "text": f"{system}\n\n{part.get('text', '')}".strip()}
                done = True
            merged.append(part)
        return merged if done else [*merged, {"type": "text", "text": system}]
    return f"{system}\n\n{content or ''}".strip()
