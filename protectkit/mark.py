"""보이지 않는 워터마크 (2중 레이어).

레이어 A (격자형): 이미지를 512x512 기준으로 정규화한 뒤 8x8 DCT 중간 주파수 계수에
    개선형 확산 스펙트럼(ISS)으로 64비트를 반복 삽입. 크기 조절·압축에 강하고 자르기에 약하다.
레이어 B (타일형): 원본 픽셀 크기 그대로, 64x64px 주기로 같은 64비트를 반복 삽입.
    추출할 때 픽셀 오프셋 64가지 x 타일 위상 64가지를 모두 탐색하므로 자르기(크롭)에 강하다.

64비트 = 소유자 ID 48비트 + CRC16.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

NBITS = 64
BLK = 8
COEFS = [(1, 2), (2, 1), (2, 2), (1, 3), (3, 1), (2, 3), (3, 2), (3, 3)]
_ROWS = np.array([c[0] for c in COEFS])
_COLS = np.array([c[1] for c in COEFS])
_NC = len(COEFS)

GRID = 512
ALPHA_GRID = 3.0
T = 8  # 타일 주기 (블록 수) → 64px
ALPHA_TILE = 2.5


def _dct_matrix(n: int = BLK) -> np.ndarray:
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] *= np.sqrt(1 / n)
    m[1:] *= np.sqrt(2 / n)
    return m


_D = _dct_matrix()


def _rng(tag: bytes) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(tag).digest()[:8], "big"))


_g = _rng(b"ProtectMark-v1")  # v0.1 ProtectMark 와 호환
_NB = GRID // BLK
_NCAR = _NB * _NB * _NC
_G_BIT = _g.permutation(np.arange(_NCAR) % NBITS)
_G_CHIP = _g.choice([-1.0, 1.0], size=_NCAR)

_t = _rng(b"ProtectKit-tile-v1")
_NSLOT = T * T * _NC
_T_BIT = _t.permutation(np.arange(_NSLOT) % NBITS)
_T_CHIP = _t.choice([-1.0, 1.0], size=_NSLOT)
_T_PER_BIT = _NSLOT // NBITS


# ------------------------------------------------------------------ 공통
def crc16(data: bytes) -> int:
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) if crc & 0x8000 else (crc << 1)
            crc &= 0xFFFF
    return crc


def payload_signs(owner_id: bytes) -> np.ndarray:
    data = owner_id + crc16(owner_id).to_bytes(2, "big")
    bits = np.unpackbits(np.frombuffer(data, dtype=np.uint8)).astype(np.float64)
    return 2 * bits - 1


def _decode(corr: np.ndarray):
    data = np.packbits((corr > 0).astype(np.uint8)).tobytes()
    owner, check = data[:6], int.from_bytes(data[6:], "big")
    return (owner.hex() if crc16(owner) == check else None)


def _block_dct(y: np.ndarray) -> np.ndarray:
    nr, nc = y.shape[0] // BLK, y.shape[1] // BLK
    b = y[: nr * BLK, : nc * BLK].reshape(nr, BLK, nc, BLK).transpose(0, 2, 1, 3)
    return _D @ b @ _D.T


def _block_idct(d: np.ndarray) -> np.ndarray:
    nr, nc = d.shape[:2]
    return (_D.T @ d @ _D).transpose(0, 2, 1, 3).reshape(nr * BLK, nc * BLK)


# ------------------------------------------------------------------ 레이어 A: 격자형
def _grid_corr(c: np.ndarray) -> np.ndarray:
    return np.bincount(_G_BIT, weights=c * _G_CHIP, minlength=NBITS) / (_NCAR / NBITS)


def _grid_embed(y: np.ndarray, signs: np.ndarray) -> np.ndarray:
    H, W = y.shape
    y512 = cv2.resize(y, (GRID, GRID), interpolation=cv2.INTER_AREA)
    d = _block_dct(y512)
    c = d[:, :, _ROWS, _COLS].reshape(-1)
    amount = signs * ALPHA_GRID - _grid_corr(c)
    d[:, :, _ROWS, _COLS] = (c + _G_CHIP * amount[_G_BIT]).reshape(_NB, _NB, _NC)
    diff = _block_idct(d) - y512
    return y + cv2.resize(diff, (W, H), interpolation=cv2.INTER_CUBIC)


def _grid_extract(y: np.ndarray):
    y512 = cv2.resize(y, (GRID, GRID), interpolation=cv2.INTER_AREA)
    corr = _grid_corr(_block_dct(y512)[:, :, _ROWS, _COLS].reshape(-1))
    return _decode(corr), float(np.mean(np.abs(corr)) / ALPHA_GRID)


# ------------------------------------------------------------------ 레이어 B: 타일형
def _tile_slots(nr: int, nc: int, pr: int = 0, pc: int = 0) -> np.ndarray:
    br = (np.arange(nr)[:, None] + pr) % T
    bc = (np.arange(nc)[None, :] + pc) % T
    return (br * T + bc)[:, :, None] * _NC + np.arange(_NC)[None, None, :]


def _tile_embed(y: np.ndarray, signs: np.ndarray) -> np.ndarray:
    nr, nc = y.shape[0] // BLK, y.shape[1] // BLK
    if nr < T or nc < T:
        return y
    d = _block_dct(y)
    c = d[:, :, _ROWS, _COLS]
    slots = _tile_slots(nr, nc)
    bits, chips = _T_BIT[slots], _T_CHIP[slots]
    n = np.bincount(bits.ravel(), minlength=NBITS)
    corr = np.bincount(bits.ravel(), weights=(c * chips).ravel(), minlength=NBITS) / n
    amount = signs * ALPHA_TILE - corr
    d[:, :, _ROWS, _COLS] = c + chips * amount[bits]
    out = y.copy()
    out[: nr * BLK, : nc * BLK] = _block_idct(d)
    return out


def _tile_extract(y: np.ndarray):
    best = (-1.0, None)
    for dy in range(BLK):
        for dx in range(BLK):
            sub = y[dy:, dx:]
            nr, nc = sub.shape[0] // BLK, sub.shape[1] // BLK
            if nr < T or nc < T:
                continue
            c = _block_dct(sub)[:, :, _ROWS, _COLS]
            S = np.zeros((T, T, _NC))
            cnt = np.zeros((T, T, 1))
            br = (np.arange(nr) % T)[:, None]
            bc = (np.arange(nc) % T)[None, :]
            np.add.at(S, (br, bc), c)
            np.add.at(cnt, (br, bc), 1)
            S /= np.maximum(cnt, 1)
            for pr in range(T):
                for pc in range(T):
                    R = np.roll(S, shift=(pr, pc), axis=(0, 1)).reshape(-1)
                    corr = np.bincount(_T_BIT, weights=R * _T_CHIP, minlength=NBITS) / _T_PER_BIT
                    score = float(np.mean(np.abs(corr)))
                    if score > best[0]:
                        best = (score, corr)
    if best[1] is None:
        return None, 0.0
    return _decode(best[1]), best[0] / ALPHA_TILE


# ------------------------------------------------------------------ 공개 API
def _luma_split(img_rgb: np.ndarray):
    ycc = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float64)
    return ycc, ycc[:, :, 0].copy()


def embed(img_rgb: np.ndarray, owner_id: bytes) -> np.ndarray:
    signs = payload_signs(owner_id)
    ycc, y = _luma_split(img_rgb)
    y = _tile_embed(y, signs)
    y = _grid_embed(y, signs)
    ycc[:, :, 0] = y
    return cv2.cvtColor(np.clip(ycc, 0, 255).round().astype(np.uint8), cv2.COLOR_YCrCb2RGB)


@dataclass
class Detection:
    found: bool
    owner_id: Optional[str]
    confidence: float
    layer: str = ""   # "grid"(크기변경 내성) / "tile"(자르기 내성)


def extract(img_rgb: np.ndarray) -> Detection:
    _, y = _luma_split(img_rgb)
    owner, conf = _grid_extract(y)
    if owner:
        return Detection(True, owner, min(conf, 1.0), "grid")
    owner2, conf2 = _tile_extract(y)
    if owner2:
        return Detection(True, owner2, min(conf2, 1.0), "tile")
    return Detection(False, None, max(conf, conf2), "")


def phash(img_rgb: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g.astype(np.float32))[:8, :8].flatten()
    bits = d[1:] > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
