"""AI 모듈 동작 확인 (모델 다운로드 필요 → CI의 ai 작업에서만 실행: pytest -m ai)."""
import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.ai


def test_edit_shield_runs(photo):
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    from protectkit.edit import EditShield
    img = Image.fromarray(photo).resize((320, 416))
    r = EditShield(("sd", "clip", "siglip")).protect(img, "medium", work_side=256, steps=3)
    assert r.image.size == img.size
    diff = np.abs(np.asarray(r.image, dtype=int) - np.asarray(img, dtype=int))
    assert diff.max() <= 9 and diff.mean() > 0      # eps 8/255 이내에서 실제로 바뀜
    assert set(r.scores) == {"sd", "clip", "siglip"}
    # 독립 검증: 보호에 쓰지 않은 모델로 잰 점수가 0~1 범위로 나와야 함
    assert r.independent_error is None
    assert r.independent_score is not None and 0.0 <= r.independent_score <= 1.0


def test_edit_shield_verify_off(photo):
    pytest.importorskip("diffusers")
    pytest.importorskip("transformers")
    from protectkit.edit import EditShield
    img = Image.fromarray(photo).resize((160, 208))
    r = EditShield(("clip",)).protect(img, "low", work_side=128, steps=1, verify=False)
    assert r.independent_score is None and r.independent_error is None


def test_face_shield_no_face(photo):
    pytest.importorskip("facenet_pytorch")
    from protectkit.face import FaceShield
    img = Image.fromarray(photo).resize((320, 416))
    out, sims = FaceShield().protect(img, "low", steps=2)
    assert sims == [] and out.size == img.size


def test_edit_shield_large_clip(photo):
    """선택 옵션: 대형 이미지 이해 인코더(CLIP ViT-L/14)도 불러와 교란도를 낼 수 있어야 함."""
    pytest.importorskip("transformers")
    pytest.importorskip("diffusers")
    from protectkit.edit import EditShield
    img = Image.fromarray(photo).resize((160, 208))
    r = EditShield(("clip_l",)).protect(img, "low", work_side=128, steps=1, verify=False)
    assert set(r.scores) == {"clip_l"} and 0.0 <= r.scores["clip_l"] <= 1.0


class _ToyTarget:
    """모델 다운로드 없이 최적화 과정을 돌려 보는 가짜 인코더: 사진을 어둡게 만들수록 손실이 줄어듦."""
    kind = "vision"

    def prepare(self, x, x0):
        pass

    def loss(self, x):
        return x.mean()

    def score(self, x):
        return 0.0


def test_edit_shield_mask_limits_bright_flat_noise():
    """밝고 평평한 왼쪽은 한도의 절반, 복잡한 오른쪽은 기존 한도. 원본 해상도로 키운 뒤에도 지켜져야 함."""
    pytest.importorskip("torch")
    import torch
    from protectkit.edit import EditShield
    shield = EditShield.__new__(EditShield)
    shield.device, shield.names, shield.targets = torch.device("cpu"), ["toy"], [_ToyTarget()]
    shield.rng = __import__("random").Random(0)
    arr = np.full((300, 400, 3), 235, np.uint8)
    blocks = np.random.default_rng(0).integers(60, 200, (75, 50), dtype=np.uint8)
    arr[:, 200:] = np.kron(blocks, np.ones((4, 4), np.uint8))[..., None]
    img = Image.fromarray(arr)

    def diff(mask_from):
        out = shield.protect(img, "medium", work_side=200, steps=20, verify=False, mask_from=mask_from).image
        return np.abs(np.asarray(out, dtype=int) - arr.astype(int))

    plain, masked = diff(None), diff(img)
    assert plain[40:260, 20:160].min() >= 7 and plain.max() <= 8
    assert masked[40:260, 20:160].max() <= 4 and masked[40:260, 20:160].min() >= 3
    assert masked[40:260, 240:380].mean() > 7 and masked.max() <= 8
    with pytest.raises(ValueError):
        diff(img.resize((100, 100)))


def test_face_shield_accepts_mask(photo):
    pytest.importorskip("facenet_pytorch")
    from protectkit.face import FaceShield
    img = Image.fromarray(photo).resize((320, 416))
    shield = FaceShield()
    shield.detect = lambda im: [(80, 100, 240, 300)]      # 사람 사진 없이 최적화 경로만 확인
    out, sims = shield.protect(img, "medium", steps=2, mask_from=img)
    diff = np.abs(np.asarray(out, dtype=int) - np.asarray(img, dtype=int))
    assert out.size == img.size and len(sims) == 1 and 0 < diff.max() <= 8
