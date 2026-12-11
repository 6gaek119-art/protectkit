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
