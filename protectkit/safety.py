"""업로드 전 안전 점검: 메타데이터 제거, 해상도 축소, 얼굴 노출 경고."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps


def exif_notes(img: Image.Image) -> List[str]:
    try:
        exif = img.getexif()
    except Exception:  # noqa: BLE001
        return []
    if not exif:
        return []
    notes = []
    if exif.get_ifd(0x8825):
        notes.append("⚠️ GPS 위치 정보가 들어 있었어요 → 지웠어요")
    if exif.get(0x0110):
        notes.append(f"기종 정보({exif.get(0x0110)})가 들어 있었어요 → 지웠어요")
    if exif.get(0x0132) or exif.get(0x9003):
        notes.append("촬영 날짜·시간 정보가 들어 있었어요 → 지웠어요")
    return notes or ["사진 메타데이터(EXIF)를 지웠어요"]


def face_notes(arr: np.ndarray) -> List[str]:
    path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    if not path.exists():
        return []
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    faces = cv2.CascadeClassifier(str(path)).detectMultiScale(gray, 1.1, 5, minSize=(40, 40))
    if len(faces) == 0:
        return []
    ratio = max(w * h for (_, _, w, h) in faces) / (arr.shape[0] * arr.shape[1])
    if ratio > 0.04:
        return [f"⚠️ 얼굴이 크고 선명하게 나온 사진이에요(화면의 {ratio:.0%}). 얼굴 보호를 켜는 걸 권장해요"]
    return [f"얼굴 {len(faces)}개 감지 - 크기가 작아 위험도는 낮은 편이에요"]


def sanitize(img: Image.Image, max_side: int = 1280) -> Tuple[Image.Image, List[str]]:
    """회전 보정 + 메타데이터 제거 + 해상도 축소. 새 RGB 이미지와 점검 메모를 돌려준다."""
    notes = exif_notes(img)
    img = ImageOps.exif_transpose(img).convert("RGB")
    clean = Image.new("RGB", img.size)
    clean.paste(img)  # 픽셀만 복사 → 어떤 메타데이터도 따라오지 않음
    if max(clean.size) > max_side:
        before = clean.size
        clean.thumbnail((max_side, max_side), Image.LANCZOS)
        notes.append(f"해상도를 {before[0]}x{before[1]} → {clean.size[0]}x{clean.size[1]}로 줄였어요 (고화질 원본 유출 방지)")
    notes += face_notes(np.asarray(clean))
    return clean, notes
