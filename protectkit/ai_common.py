"""AI 보호 모듈 공통 유틸."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

# eps: 픽셀당 최대 변화량(0~1), steps: 최적화 반복 횟수
PRESETS = {
    "low": dict(eps=4 / 255, steps=60),
    "medium": dict(eps=8 / 255, steps=120),
    "high": dict(eps=12 / 255, steps=200),
}


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def to_tensor(img: Image.Image, device) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0)
    return x.permute(2, 0, 1).unsqueeze(0).to(device)


def to_array(x: torch.Tensor) -> np.ndarray:
    return (x[0].clamp(0, 1).permute(1, 2, 0).detach().cpu().numpy() * 255).round().astype(np.uint8)
