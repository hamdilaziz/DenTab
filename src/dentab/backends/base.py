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
