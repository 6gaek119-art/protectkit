"""보이지 않는 워터마크 (2중 레이어).

레이어 A (격자형): 이미지를 512x512 기준으로 정규화한 뒤 8x8 DCT 중간 주파수 계수에
    개선형 확산 스펙트럼(ISS)으로 64비트를 반복 삽입. 크기 조절·압축에 강하고 자르기에 약하다.
레이어 B (타일형): 원본 픽셀 크기 그대로, 64x64px 주기로 같은 64비트를 반복 삽입.
    추출할 때 픽셀 오프셋 64가지 x 타일 위상 64가지를 모두 탐색하므로 자르기(크롭)에 강하다.

두 레이어 모두 그대로 찾지 못하면 좌우 반전과 약한 회전(±5°)을 되돌려 가며 다시 찾는다.
삽입 방식은 바뀌지 않았으므로 이전 버전으로 보호한 사진에도 적용된다.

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


# ------------------------------------------------------------------ 좌우 반전·약한 회전 탐색
# 우연한 오검출을 막기 위해, 각도마다 해독하지 않고 레이어별로 신호가 가장 강한 위치 하나만 해독하며
# 그 신호가 다른 후보(표식이 없을 때의 잡음 수준)보다 뚜렷하게 강할 때만 인정한다.
MAX_ANGLE = 5.0
SEARCH_WIN = 1024      # 타일형 탐색에 쓰는 가운데 영역 (px)
MIN_PEAK = 1.6         # 최고 신호 / 후보 중앙값 (표식 없는 시험 사진에서는 최대 1.53)
MIN_STRENGTH = 0.2     # 삽입 세기 대비 최소 신호
_REFINE = np.arange(-0.15, 0.151, 0.05)


def _angles(step: float) -> np.ndarray:
    n = int(round(MAX_ANGLE / step))
    return np.arange(-n, n + 1) * step


def _rotate(y: np.ndarray, angle: float, border: int = cv2.BORDER_REFLECT) -> np.ndarray:
    """가운데를 중심으로 반시계 방향 angle 도 회전 (크기 유지)."""
    if angle == 0:
        return y
    h, w = y.shape[:2]
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1.0)
    return cv2.warpAffine(y, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=border)


def _tile_templates() -> np.ndarray:
    """비트별 64x64px 타일 무늬의 푸리에 변환 (64, 64, 33)."""
    d = np.zeros((NBITS, T, T, _NC))
    d.reshape(NBITS, -1)[_T_BIT, np.arange(_NSLOT)] = _T_CHIP / _T_PER_BIT
    full = np.zeros((NBITS, T, T, BLK, BLK))
    full[..., _ROWS, _COLS] = d
    return np.conj(np.fft.rfft2(np.stack([_block_idct(f) for f in full])))


_T_FFT = _tile_templates()


def _fold(y: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """64px 주기로 겹쳐 평균낸 타일. 워터마크만 남고 사진 내용은 상쇄된다."""
    P = T * BLK

    def add(a):
        a = np.pad(a, ((0, -a.shape[0] % P), (0, -a.shape[1] % P)))
        return a.reshape(-1, P, a.shape[1] // P, P).sum(axis=(0, 2), dtype=np.float64)
    return add(y * weight) / np.maximum(add(weight), 1e-6)


def _tile_corr(tile: np.ndarray) -> np.ndarray:
    """모든 픽셀 이동(64x64)에 대한 비트별 상관 (64비트, 64, 64)."""
    return np.fft.irfft2(np.fft.rfft2(tile)[None] * _T_FFT, s=tile.shape)


def _tile_peak(tile: np.ndarray):
    """신호가 가장 강한 픽셀 이동의 (점수, 비트별 상관, 이동)."""
    corr = _tile_corr(tile)
    score = np.abs(corr).mean(axis=0)
    r, c = np.unravel_index(int(score.argmax()), score.shape)
    return float(score[r, c]), corr[:, r, c], (r, c)


@dataclass
class _Peak:
    score: float
    corr: np.ndarray
    shift: tuple
    flipped: bool
    angle: float


def _search(measure, step: float, alpha: float) -> Optional[_Peak]:
    """measure(각도) → [원래 방향, 좌우 반전] 각각의 (점수, 상관, 이동).

    거칠게 훑은 뒤 최고점 주변만 촘촘히 다시 재고, 잡음보다 뚜렷하지 않으면 None.
    """
    def scan(angles):
        return [_Peak(*m, flipped=bool(f), angle=float(a)) for a in angles for f, m in enumerate(measure(float(a)))]

    coarse = scan(_angles(step))
    best = max(coarse, key=lambda p: p.score)
    floor = float(np.median([p.score for p in coarse]))
    best = max([best] + scan(best.angle + _REFINE), key=lambda p: p.score)
    return best if best.score >= max(MIN_PEAK * floor, MIN_STRENGTH * alpha) else None


def _tile_search(y: np.ndarray):
    H, W = y.shape
    h, w = min(H, SEARCH_WIN), min(W, SEARCH_WIN)
    if min(h, w) < T * BLK:
        return None, None
    y = y[(H - h) // 2:, (W - w) // 2:][:h, :w].astype(np.float32)
    # 사진 내용(저주파·강한 윤곽선)을 눌러 두면 약한 워터마크의 위치가 더 잘 드러난다
    raw = y - cv2.GaussianBlur(y, (0, 0), 4)
    clipped = np.clip(raw, -12, 12)
    ones = np.ones_like(y)

    def fold(img, a):
        return _fold(_rotate(img, a, cv2.BORDER_CONSTANT), _rotate(ones, a, cv2.BORDER_CONSTANT))

    def measure(a):
        tile = fold(clipped, a)
        return _tile_peak(tile), _tile_peak(tile[:, ::-1])

    peak = _search(measure, 0.2, ALPHA_TILE)
    if peak is None:
        return None, None
    owner = _decode(peak.corr)
    if owner is None:   # 눌러 둔 내용 때문에 비트가 틀릴 수 있으니, 같은 위치를 원 신호로 한 번 더
        tile = fold(raw, peak.angle)
        r, c = peak.shift
        owner = _decode(_tile_corr(tile[:, ::-1] if peak.flipped else tile)[:, r, c])
    return owner, peak


def _grid_search(y: np.ndarray):
    k = 2 * GRID / max(y.shape)
    if k < 1:
        y = cv2.resize(y, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)

    def measure(a):
        y512 = cv2.resize(_rotate(y, a), (GRID, GRID), interpolation=cv2.INTER_AREA)
        corrs = [_grid_corr(_block_dct(v)[:, :, _ROWS, _COLS].reshape(-1)) for v in (y512, y512[:, ::-1])]
        return [(float(np.mean(np.abs(c))), c, (0, 0)) for c in corrs]

    peak = _search(measure, 0.25, ALPHA_GRID)
    return (_decode(peak.corr) if peak else None), peak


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
    flipped: bool = False   # 좌우 반전된 사본인지
    angle: float = 0.0      # 바로 세우려면 반시계 방향으로 돌려야 하는 각도 (도)

    def restore(self, img_rgb: np.ndarray) -> np.ndarray:
        """찾아낸 회전과 좌우 반전을 되돌린 이미지 (증명서의 원본과 비교하는 용도)."""
        img = _rotate(img_rgb, self.angle, cv2.BORDER_REPLICATE)
        return img[:, ::-1].copy() if self.flipped else img


def extract(img_rgb: np.ndarray) -> Detection:
    _, y = _luma_split(img_rgb)
    owner, conf = _grid_extract(y)
    if owner:
        return Detection(True, owner, min(conf, 1.0), "grid")
    owner2, conf2 = _tile_extract(y)
    if owner2:
        return Detection(True, owner2, min(conf2, 1.0), "tile")
    # 여기부터는 반전·회전된 사본 탐색 (표식이 없는 사진은 이 때문에 확인이 몇 초 더 걸린다)
    for layer, search, alpha in (("tile", _tile_search, ALPHA_TILE), ("grid", _grid_search, ALPHA_GRID)):
        owner, peak = search(y)
        if owner:
            return Detection(True, owner, min(peak.score / alpha, 1.0), layer, peak.flipped, peak.angle)
    return Detection(False, None, max(conf, conf2), "")


def phash(img_rgb: np.ndarray) -> int:
    g = cv2.resize(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY), (32, 32), interpolation=cv2.INTER_AREA)
    d = cv2.dct(g.astype(np.float32))[:8, :8].flatten()
    bits = d[1:] > np.median(d[1:])
    return int("".join("1" if b else "0" for b in bits), 2)


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")
