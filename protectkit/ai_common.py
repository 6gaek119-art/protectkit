"""AI 보호 모듈 공통 유틸."""
from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from PIL import Image

from .perceptual import noise_scale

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


def eps_map(eps: float, x: torch.Tensor, mask_from: Optional[Image.Image]) -> torch.Tensor:
    """픽셀별 노이즈 한도 (1,1,H,W). mask_from 이 없으면 모든 픽셀이 eps 로 같다.

    mask_from 에는 노이즈를 넣기 전 사진을 준다. (이미 노이즈가 들어간 사진은 평평한 곳도 복잡해 보임)
    """
    if mask_from is None:
        return torch.full_like(x[:, :1], eps)
    m = noise_scale(np.asarray(mask_from.convert("RGB")))
    if m.shape != tuple(x.shape[2:]):
        raise ValueError(f"마스크용 사진 크기가 달라요: {m.shape} != {tuple(x.shape[2:])}")
    return torch.from_numpy(m).to(x.device)[None, None] * eps


def clamp_to(delta: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    """노이즈를 픽셀별 한도(±limit) 안으로 자른다."""
    return torch.maximum(torch.minimum(delta, limit), -limit)
