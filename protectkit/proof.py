"""서명 키, 원본 증명서 발급, 의심 이미지 확인."""
from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

import numpy as np
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from PIL import Image, ImageOps

from . import __version__
from . import mark
from . import timestamp as tsa

KEY_DIR = Path.home() / ".protectkit"
LEGACY_KEY = Path.home() / ".protectmark" / "private_key.pem"  # ProtectMark v0.1 키 이어 쓰기


def load_or_create_key(key_dir: Optional[Path] = None) -> Ed25519PrivateKey:
    key_dir = key_dir or KEY_DIR
    path = key_dir / "private_key.pem"
    if not path.exists() and key_dir == KEY_DIR and LEGACY_KEY.exists():
        path = LEGACY_KEY
    if path.exists():
        return serialization.load_pem_private_key(path.read_bytes(), password=None)
    key_dir.mkdir(parents=True, exist_ok=True)
    key = Ed25519PrivateKey.generate()
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    try:
        path.chmod(0o600)
    except OSError:
        pass
    return key


def pub_bytes(key: Ed25519PrivateKey) -> bytes:
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def owner_id_of(pub: bytes) -> bytes:
    return hashlib.sha256(pub).digest()[:6]


UNSIGNED = ("signature", "timestamp")   # 서명 대상에서 빠지는 칸 (타임스탬프는 서명 뒤에 붙임)


def _canonical(cert: dict, keep=()) -> bytes:
    body = {k: v for k, v in cert.items() if k not in UNSIGNED or k in keep}
    return json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def stamp_digest(cert: dict) -> bytes:
    """타임스탬프를 받는 대상: 서명까지 포함한 증명서 전체의 SHA-256."""
    return tsa.sha256(_canonical(cert, keep=("signature",)))


def add_timestamp(cert: dict, url: str = tsa.DEFAULT_TSA, post=None) -> dict:
    """서명된 증명서에 RFC 3161 공개 타임스탬프를 붙인다 (TSA 에는 해시만 전송). 실패하면 TimestampError."""
    if "signature" not in cert:
        raise tsa.TimestampError("서명되지 않은 증명서에는 타임스탬프를 붙일 수 없어요")
    digest = stamp_digest(cert)
    token, info = tsa.request_token(digest, url, post=post)
    cert["timestamp"] = {
        "standard": "RFC 3161",
        "tsa": url,
        "hash": "sha256",
        "digest": digest.hex(),
        "time": info.time.isoformat(),
        "token": base64.b64encode(token).decode(),
    }
    return cert


def check_timestamp(cert: dict) -> Optional[tsa.TokenCheck]:
    """증명서에 붙은 타임스탬프를 확인한다. 타임스탬프가 없으면 None."""
    ts = cert.get("timestamp")
    if not ts:
        return None
    try:
        token = base64.b64decode(ts["token"], validate=True)
    except (KeyError, TypeError, ValueError):
        return tsa.TokenCheck(False, "타임스탬프 토큰을 읽을 수 없어요")
    return tsa.check_token(token, stamp_digest(cert))


def timestamp_lines(cert: dict) -> List[str]:
    chk = check_timestamp(cert)
    if chk is None:
        return []
    if not chk.ok:
        return [f"⚠️ 공개 타임스탬프 확인 실패: {chk.reason}"]
    t = chk.info.time.strftime("%Y-%m-%d %H:%M:%S UTC")
    return [f"🕒 공개 타임스탬프 유효 ✅ - {t} 에 이 증명서가 이미 있었다는 제3자(TSA) 증거예요 "
            f"(발급: {chk.info.tsa_subject}. TSA 인증서의 신뢰 체인은 openssl 로 따로 확인할 수 있어요)"]


def make_cert(arr: np.ndarray, key: Ed25519PrivateKey, label: str = "", protections: Optional[list] = None) -> dict:
    pub = pub_bytes(key)
    cert = {
        "app": "ProtectKit",
        "version": __version__,
        "label": label,
        "owner_id": owner_id_of(pub).hex(),
        "public_key": base64.b64encode(pub).decode(),
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "width": int(arr.shape[1]),
        "height": int(arr.shape[0]),
        "phash": f"{mark.phash(arr):016x}",
        "protections": protections or [],
    }
    cert["signature"] = base64.b64encode(key.sign(_canonical(cert))).decode()
    return cert


def check_signature(cert: dict) -> bool:
    try:
        pub = base64.b64decode(cert["public_key"])
        Ed25519PublicKey.from_public_bytes(pub).verify(base64.b64decode(cert["signature"]), _canonical(cert))
        return owner_id_of(pub).hex() == cert["owner_id"]
    except (InvalidSignature, KeyError, ValueError, TypeError):
        return False


def verify(img: Image.Image, proofs: List[dict], my_owner_id: Optional[str] = None) -> List[str]:
    arr = np.asarray(ImageOps.exif_transpose(img).convert("RGB"))
    lines = []
    det = mark.extract(arr)
    if det.found:
        who = " (내 키로 넣은 워터마크예요)" if my_owner_id and det.owner_id == my_owner_id else ""
        how = "자르기 내성 레이어에서 찾음" if det.layer == "tile" else "크기 변경 내성 레이어에서 찾음"
        lines.append(f"🔎 워터마크 발견 - 소유자 ID {det.owner_id}{who}, 신호 세기 {det.confidence:.0%} ({how})")
        moved = (["좌우 반전"] if det.flipped else []) + ([f"약 {abs(det.angle):.1f}° 회전"] if abs(det.angle) >= 0.1 else [])
        if moved:
            lines.append(f"↔️ {', '.join(moved)}된 사본이에요. 되돌린 모습으로 증명서와 비교했어요")
            arr = det.restore(arr)   # 증명서의 지문(phash)은 바로 선 원본 기준
    else:
        lines.append("워터마크를 찾지 못했어요 (보호하지 않은 사진이거나, 심하게 변형됐을 수 있어요)")

    h = mark.phash(arr)
    best = None
    for cert in proofs:
        try:
            dist = mark.hamming(h, int(cert["phash"], 16))
        except (KeyError, ValueError, TypeError):
            continue
        if best is None or dist < best[0]:
            best = (dist, cert)
    if best:
        dist, cert = best
        ok = check_signature(cert)
        sig = "서명 유효 ✅" if ok else "서명 무효 ❌ (증명서가 위조·수정됨)"
        name = cert.get("label") or cert.get("created", "")
        if dist <= 10:
            lines.append(f"📄 증명서 '{name}'의 사진과 매우 비슷해요 (차이 {dist}/63) - {sig}")
        elif dist <= 22:
            lines.append(f"📄 증명서 '{name}'의 사진을 변형한 것일 수 있어요 (차이 {dist}/63) - {sig}")
        else:
            lines.append(f"가장 가까운 증명서와도 많이 달라요 (차이 {dist}/63) - 잘렸거나 크게 바뀐 사진일 수 있어요")
        if dist <= 22:
            lines += timestamp_lines(cert)
        if det.found and ok and det.owner_id == cert.get("owner_id"):
            lines.append(f"✅ 결론: 증명서 발급자(생성 {cert.get('created')})의 사진에서 나온 이미지라는 강한 근거가 있어요. "
                         "신고·삭제 요청 때 이 결과와 증명서를 함께 제출하세요")
    elif proofs:
        lines.append("비교할 수 있는 증명서가 없어요")
    return lines
