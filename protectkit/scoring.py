"""교란도 점수 해석과 '독립 검증' 안내 문구 (torch 없이 동작하는 부분).

독립 검증: 보호(노이즈 최적화)에 전혀 쓰지 않은 별도 모델로 교란도를 다시 재는 것.
보호에 쓴 모델로 잰 점수는 '시험 문제를 보고 푼 점수'라 실제보다 높게 나오기 쉽다.
처음 보는 모델에서 얼마나 효과가 남는지(전이)를 보면, ChatGPT 같은 비공개 AI에서의 효과를
조금 더 현실적으로 가늠할 수 있다. 다만 이것도 보장은 아니다.
"""
from __future__ import annotations

from typing import List, Optional

# 독립 검증 모델: 보호 대상(clip = openai/clip-vit-base-patch16, siglip)과 다른 CLIP 변형
VERIFIER_REPO = "openai/clip-vit-base-patch32"
VERIFIER_LABEL = "CLIP ViT-B/32"


def similarity_to_score(sim: float) -> float:
    """원본·보호본 임베딩의 코사인 유사도 → 교란도 0~1 (높을수록 AI가 다르게 읽음)."""
    return max(0.0, min(1.0, 1.0 - float(sim)))


def verdict(score: float) -> str:
    return "강함" if score >= 0.5 else ("보통" if score >= 0.25 else "약함")


def independent_notes(score: Optional[float], error: Optional[str] = None) -> List[str]:
    """결과 화면에 보여 줄 독립 검증 안내 문구."""
    if score is None:
        if error:
            return [f"⚠️ 독립 검증 모델({VERIFIER_LABEL})을 불러오지 못해 독립 검증 점수는 생략했어요: {error}"]
        return []
    return [
        f"🔎 독립 검증 점수 {score:.0%} ({verdict(score)}) — 보호에 쓰지 않은 {VERIFIER_LABEL} 모델로 잰 교란도",
        "   ※ 처음 보는 모델 기준이라 위 점수들보다 낮게 나오는 게 정상이에요. "
        "비공개 AI(ChatGPT 등)에서의 효과를 가늠하는 참고치일 뿐, 효과를 보장하지는 않아요.",
    ]
