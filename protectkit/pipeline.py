"""전체 보호 순서: 안전 점검 → 얼굴 보호 → AI 편집·딥페이크 방해 → 워터마크 + 증명서."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np
from PIL import Image

from . import mark, perceptual, proof, safety
from . import timestamp as tsa
from .scoring import independent_notes, verdict as _verdict


def has_face() -> bool:
    return importlib.util.find_spec("torch") is not None and importlib.util.find_spec("facenet_pytorch") is not None


def has_edit() -> bool:
    return all(importlib.util.find_spec(m) is not None for m in ("torch", "diffusers", "transformers"))


@dataclass
class Options:
    face: bool = False
    edit: bool = False
    edit_targets: Sequence[str] = ("sd", "clip", "siglip")   # 선택: flux, clip_l (protectkit.targets)
    strength: str = "medium"
    verify: bool = True        # 보호에 쓰지 않은 별도 모델로 '독립 검증 점수' 측정
    perceptual: bool = True    # 밝고 평평한 영역의 노이즈 줄이기 (low 강도에는 적용 안 함)
    max_side: int = 1280
    sign: bool = True          # 워터마크 + 증명서 (공용 서버 모드에서는 끔)
    timestamp: bool = False    # 증명서에 RFC 3161 공개 타임스탬프 첨부 (TSA 에 해시만 전송, 인터넷 필요)
    tsa_url: str = tsa.DEFAULT_TSA
    label: str = ""


@dataclass
class Result:
    image: Image.Image
    proof: Optional[dict]
    notes: List[str] = field(default_factory=list)
    ai_view_before: Optional[Image.Image] = None
    ai_view_after: Optional[Image.Image] = None


_cache: Dict[str, object] = {}


def _face_shield():
    if "face" not in _cache:
        from .face import FaceShield
        _cache["face"] = FaceShield()
    return _cache["face"]


def _edit_shield(targets: Sequence[str]):
    k = "edit:" + ",".join(targets)
    if k not in _cache:
        from .edit import EditShield
        _cache[k] = EditShield(targets)
    return _cache[k]


def stamp_note(cert: dict, url: str = tsa.DEFAULT_TSA, post=None) -> str:
    """증명서에 공개 타임스탬프를 붙이고 결과 안내 한 줄을 돌려준다. 실패해도 증명서는 그대로 쓸 수 있다."""
    try:
        proof.add_timestamp(cert, url, post=post)
    except tsa.TimestampError as e:
        return f"⚠️ 공개 타임스탬프를 붙이지 못했어요 ({e}). 증명서는 그대로 쓸 수 있고, 나중에 `protectkit stamp` 로 다시 시도할 수 있어요"
    t = cert["timestamp"]["time"].replace("+00:00", " UTC").replace("T", " ")
    return f"🕒 공개 타임스탬프를 붙였어요 ({t}, {url}) - 이 시각에 증명서가 있었다는 제3자 증거예요"


def protect(img: Image.Image, opts: Options, key=None,
            progress: Optional[Callable[[float, str], None]] = None) -> Result:
    def step(frac, msg):
        if progress:
            progress(frac, msg)

    step(0.0, "안전 점검 중")
    clean, notes = safety.sanitize(img, opts.max_side)
    done = []
    res = Result(clean, None, notes)
    # 노이즈를 넣기 전 사진으로 '눈에 잘 띄는 영역'을 판단한다
    mask_from = clean if opts.perceptual and opts.strength in perceptual.STRENGTHS else None

    if opts.face:
        if not has_face():
            notes.append("⚠️ 얼굴 보호 모듈이 설치되지 않아 건너뛰었어요 (pip install \"protectkit[face]\" 후 pip install --no-deps facenet-pytorch==2.6.0)")
        else:
            step(0.05, "얼굴 보호 모델 불러오는 중")
            out, sims = _face_shield().protect(clean, opts.strength,
                                               progress=lambda i, n: step(0.05 + 0.4 * i / n, "얼굴 보호 중"),
                                               mask_from=mask_from)
            if sims:
                clean = out
                done.append("face")
                for i, s in enumerate(sims, 1):
                    notes.append(f"🛡️ 얼굴 {i}: 원본과의 유사도 {s:.2f} (낮을수록 보호 강함)")
            else:
                notes.append("얼굴을 찾지 못해 얼굴 보호는 건너뛰었어요")

    if opts.edit:
        if not has_edit():
            notes.append("⚠️ 편집 방지 모듈이 설치되지 않아 건너뛰었어요 (pip install \"protectkit[edit]\")")
        else:
            step(0.45, "편집 방지 모델 불러오는 중")
            r = _edit_shield(tuple(opts.edit_targets)).protect(
                clean, opts.strength, progress=lambda i, n: step(0.45 + 0.45 * i / n, "AI 편집·딥페이크 방해 중"),
                verify=opts.verify, mask_from=mask_from)
            clean = r.image
            done.append("edit")
            from .targets import TARGETS
            for name, s in r.scores.items():
                notes.append(f"🛡️ {TARGETS.get(name, name)} 교란도 {s:.0%} ({_verdict(s)})")
            if opts.verify:
                notes += independent_notes(getattr(r, "independent_score", None),
                                           getattr(r, "independent_error", None))
            res.ai_view_before, res.ai_view_after = r.ai_view_before, r.ai_view_after

    if done and mask_from is not None:
        notes += perceptual.scale_notes(perceptual.noise_scale(np.asarray(mask_from)))

    arr = np.asarray(clean)
    if opts.sign:
        step(0.92, "워터마크와 증명서 만드는 중")
        key = key or proof.load_or_create_key()
        owner = proof.owner_id_of(proof.pub_bytes(key))
        arr = mark.embed(arr, owner)
        det = mark.extract(arr)
        notes.append("✅ 보이지 않는 워터마크를 넣었어요 (크기 변경·자르기에 강한 2중 구조)"
                     if det.found and det.owner_id == owner.hex() else "⚠️ 워터마크 확인에 실패했어요")
        res.proof = proof.make_cert(arr, key, opts.label, done + ["watermark"])
        notes.append("✅ 전자서명된 원본 증명서를 만들었어요 (.proof.json - 따로 보관하세요)")
        if opts.timestamp:
            step(0.96, "공개 타임스탬프 받는 중")
            notes.append(stamp_note(res.proof, opts.tsa_url))

    res.image = Image.fromarray(arr)
    res.notes = notes
    step(1.0, "완료")
    return res
