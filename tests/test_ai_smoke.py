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


def test_face_shield_no_face(photo):
    pytest.importorskip("facenet_pytorch")
    from protectkit.face import FaceShield
    img = Image.fromarray(photo).resize((320, 416))
    out, sims = FaceShield().protect(img, "low", steps=2)
    assert sims == [] and out.size == img.size
