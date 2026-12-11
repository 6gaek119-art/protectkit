"""AI 편집·딥페이크 방해 대상 목록과 선택값 검사 (torch 없이 동작).

기본 조합은 가볍고 빠른 모델 위주이고, 더 큰 이미지 이해 인코더는 선택해서 앙상블에 더할 수 있다.
앙상블이 다양하고 클수록 처음 보는 모델(비공개 AI 포함)로 효과가 전이될 가능성이 높아진다는 연구가 있지만,
보장은 아니며 계산 시간·다운로드 용량이 늘어난다.
"""
from __future__ import annotations

from typing import Iterable, Tuple, Union

TARGETS = {
    "sd": "Stable Diffusion 인코더",
    "flux": "FLUX 인코더",
    "clip": "CLIP 이미지 이해 인코더",
    "siglip": "SigLIP 이미지 이해 인코더",
    "clip_l": "CLIP ViT-L/14 대형 이미지 이해 인코더",
}
DEFAULT_TARGETS = ("sd", "clip", "siglip")   # 'ChatGPT 등 대비' 기본 조합
# 선택 대상: 이름 → 안내 문구 (용량·속도)
OPTIONAL_TARGETS = {
    "flux": "최신 FLUX 계열 대비 (약 170MB, 느림)",
    "clip_l": "더 큰 이미지 이해 모델 CLIP ViT-L/14 추가 (약 1.7GB, 계산 2~3배)",
}


def parse_targets(value: Union[str, Iterable[str]]) -> Tuple[str, ...]:
    """'sd, clip,clip_l' 같은 입력을 검사해 중복 없는 튜플로 돌려준다. 잘못된 이름이면 ValueError."""
    items = value.split(",") if isinstance(value, str) else list(value)
    out = []
    for raw in items:
        t = raw.strip().lower().replace("-", "_")
        if not t:
            continue
        if t not in TARGETS:
            raise ValueError(f"알 수 없는 대상 '{raw.strip()}' — 사용할 수 있는 대상: {', '.join(TARGETS)}")
        if t not in out:
            out.append(t)
    if not out:
        raise ValueError("편집 방해 대상을 하나 이상 골라 주세요")
    return tuple(out)


def build_targets(flux: bool = False, large: bool = False) -> Tuple[str, ...]:
    """웹 화면 선택지(체크박스) → 대상 조합."""
    return DEFAULT_TARGETS + (("flux",) if flux else ()) + (("clip_l",) if large else ())
