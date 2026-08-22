from __future__ import annotations

import hashlib
from io import BytesIO

import numpy as np
from PIL import Image, ImageFilter

DEGRADATION_SUITE = [
    {"name": "jpeg", "levels": [90, 70, 50, 30]},
    {"name": "downscale", "levels": [2.0, 3.0, 4.0]},
    {"name": "blur_gaussian", "levels": [0.8, 1.5, 2.5]},
    {"name": "noise_gaussian", "levels": [5, 10, 20]},
    {"name": "rotate", "levels": [2.0, 5.0, 8.0]},
    {"name": "occlusion", "levels": [0.03, 0.07, 0.12]},
]


def fmt_level(value) -> str:
    text = str(value) if isinstance(value, int) else f"{value:g}"
    return text.replace(".", "p").replace("-", "m")


def degradation_key(name: str, level) -> str:
    return f"{name}_{fmt_level(level)}"


def deterministic_rng(seed: int, filename: str, key: str) -> np.random.Generator:
    digest = hashlib.md5(f"{seed}|{filename}|{key}".encode()).hexdigest()[:16]
    return np.random.default_rng(int(digest, 16))


def apply_degradation(img: Image.Image, name: str, level, rng: np.random.Generator) -> Image.Image:
    """Apply the deterministic degradation protocol used in the DenTab experiments."""
    img = img.convert("RGB")
    width, height = img.size

    if name == "jpeg":
        buffer = BytesIO()
        img.save(buffer, format="JPEG", quality=int(level), optimize=True, progressive=False)
        buffer.seek(0)
        return Image.open(buffer).convert("RGB")

    if name == "downscale":
        factor = float(level)
        small = img.resize(
            (max(1, int(width / factor)), max(1, int(height / factor))),
            Image.Resampling.BILINEAR,
        )
        return small.resize((width, height), Image.Resampling.BILINEAR)

    if name == "blur_gaussian":
        return img.filter(ImageFilter.GaussianBlur(float(level)))

    if name == "noise_gaussian":
        arr = np.asarray(img).astype(np.float32)
        arr = np.clip(arr + rng.normal(0, float(level), arr.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(arr)

    if name == "rotate":
        sign = -1 if rng.random() < 0.5 else 1
        return img.rotate(
            sign * float(level),
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=(255, 255, 255),
        )

    if name == "occlusion":
        ratio = float(level)
        area = max(1.0, width * height * ratio)
        # Same log-uniform aspect-ratio sampling used by the research protocol.
        aspect = float(np.exp(rng.uniform(np.log(0.3), np.log(3.0))))
        occ_w = min(width, max(1, int(np.sqrt(area * aspect))))
        occ_h = min(height, max(1, int(np.sqrt(area / aspect))))
        x = int(rng.integers(0, max(1, width - occ_w + 1)))
        y = int(rng.integers(0, max(1, height - occ_h + 1)))
        out = img.copy()
        out.paste((255, 255, 255), (x, y, x + occ_w, y + occ_h))
        return out

    raise ValueError(f"Unknown degradation: {name}")
