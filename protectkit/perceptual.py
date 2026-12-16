"""지각 기반 노이즈 마스크: 눈에 잘 띄는 '밝고 평평한' 영역의 노이즈를 줄인다 (torch 없이 동작).

하늘·흰 벽·밝은 피부처럼 밝고 무늬가 없는 곳은 작은 노이즈도 얼룩처럼 보이고,
머리카락·옷 무늬·나뭇잎처럼 복잡한 곳은 같은 크기의 노이즈도 잘 보이지 않는다.
픽셀마다 허용할 노이즈 크기의 비율(MIN_SCALE~1)을 계산해, AI 방해 노이즈의 한도(eps)에 곱해서 쓴다.

한도를 늘리는 곳은 없으므로 어느 픽셀도 기존 한도를 넘지 않는다. 대신 보호 효과도 그만큼 약해질 수 있다.
그래서 노이즈가 원래 작은 '약하게(low)' 강도에는 적용하지 않는다. (얻는 것보다 잃는 보호 효과가 큼)
"""
from __future__ import annotations

from typing import List

import cv2
import numpy as np

MIN_SCALE = 0.5            # 가장 눈에 띄는 영역에 남기는 노이즈 비율 (0으로 두면 그 영역은 보호가 사라짐)
_BRIGHT = (0.45, 0.75)     # 밝기(0~1): 이 아래는 줄이지 않고, 이 위는 최대로 줄임
_TEXTURE = (3.0, 10.0)     # 주변 밝기 표준편차(0~255): 이 아래는 평평함, 이 위는 복잡함
_WIN = 7
STRENGTHS = ("medium", "high")   # 마스크를 적용하는 보호 강도


def _smoothstep(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3 - 2 * t)


def noise_scale(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 이미지(H,W,3) → 픽셀별 노이즈 허용 비율 (H,W) float32, MIN_SCALE~1."""
    y = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2GRAY).astype(np.float32)
    mean = cv2.blur(y, (_WIN, _WIN))
    std = np.sqrt(np.maximum(cv2.blur(y * y, (_WIN, _WIN)) - mean * mean, 0))
    # 윤곽선 바로 옆의 평평한 면까지 '복잡함'으로 번지면 테두리를 따라 노이즈가 남아 보이므로 번진 만큼 되돌린다
    std = cv2.erode(std, np.ones((_WIN, _WIN), np.uint8))
    visible = _smoothstep(mean / 255.0, *_BRIGHT) * (1.0 - _smoothstep(std, *_TEXTURE))
    scale = 1.0 - (1.0 - MIN_SCALE) * visible
    # 경계가 눈에 띄지 않게 부드럽게 잇는다
    return np.clip(cv2.GaussianBlur(scale, (0, 0), 2.0), MIN_SCALE, 1.0).astype(np.float32)


def scale_notes(scale: np.ndarray) -> List[str]:
    """결과 화면에 보여 줄 안내 문구. 줄인 영역이 거의 없으면 빈 목록."""
    part = float((scale < 0.9).mean())
    if part < 0.01:
        return []
    return [f"👁️ 밝고 평평한 영역(사진의 {part:.0%})은 눈에 덜 띄도록 노이즈 한도를 최대 {1 - MIN_SCALE:.0%}까지 줄였어요 "
            "(보호 효과가 조금 약해질 수 있어요)"]
