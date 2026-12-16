"""지각 기반 노이즈 마스크: 밝고 평평한 영역만 줄이고, 파이프라인·명령줄에 연결되는지 확인 (AI 모델 없이)."""
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from protectkit import cli, perceptual, pipeline
from protectkit.perceptual import MIN_SCALE, noise_scale
from protectkit.pipeline import Options


def _flat(v, size=(96, 96)):
    return np.full((*size, 3), v, np.uint8)


def _textured(size=(96, 96)):
    g = np.random.default_rng(0).integers(120, 256, size, dtype=np.uint8)
    return np.repeat(g[..., None], 3, -1)


def test_only_bright_flat_area_is_reduced():
    assert np.allclose(noise_scale(_flat(235)), MIN_SCALE)       # 밝고 평평함 → 최대로 줄임
    assert np.allclose(noise_scale(_flat(40)), 1.0)              # 어두움 → 그대로
    assert noise_scale(_textured()).min() > 0.95                 # 밝지만 복잡함 → 그대로


def test_scale_range_shape_and_input_untouched(photo):
    before = photo.copy()
    s = noise_scale(photo)
    assert s.shape == photo.shape[:2] and s.dtype == np.float32
    assert s.min() >= MIN_SCALE > 0 and s.max() <= 1.0           # 한도를 늘리거나 보호를 없애는 곳은 없음
    assert np.array_equal(photo, before)


def test_flat_side_of_edge_is_still_reduced_and_smooth():
    img = np.concatenate([_flat(235), _flat(20)], axis=1)
    row = noise_scale(img)[48]
    assert row[96 - 12] < MIN_SCALE + 0.1                         # 윤곽선 근처 밝은 면도 줄어듦
    assert row[-1] == pytest.approx(1.0)
    assert np.abs(np.diff(row)).max() < 0.2                       # 급격한 경계 없음


def test_notes_are_honest():
    text = "".join(perceptual.scale_notes(noise_scale(_flat(235))))
    assert "100%" in text and "약해질 수 있어요" in text
    assert perceptual.scale_notes(noise_scale(_flat(40))) == []


class _FakeShield:
    """들어온 사진을 바꿔 돌려주고, 받은 mask_from 을 기록한다."""

    def __init__(self, face):
        self.face, self.masks = face, []

    def protect(self, img, strength, progress=None, verify=True, mask_from=None):
        self.masks.append(mask_from)
        out = Image.fromarray(255 - np.asarray(img))
        if self.face:
            return out, [0.1]
        return SimpleNamespace(image=out, scores={}, ai_view_before=None, ai_view_after=None)


@pytest.fixture
def shields(monkeypatch):
    f, e = _FakeShield(True), _FakeShield(False)
    monkeypatch.setattr(pipeline, "has_face", lambda: True)
    monkeypatch.setattr(pipeline, "has_edit", lambda: True)
    monkeypatch.setattr(pipeline, "_face_shield", lambda: f)
    monkeypatch.setattr(pipeline, "_edit_shield", lambda targets: e)
    return f, e


def _protect(**kw):
    return pipeline.protect(Image.fromarray(_flat(235)), Options(face=True, edit=True, sign=False, **kw))


@pytest.mark.parametrize("strength", ["medium", "high"])
def test_pipeline_masks_from_clean_photo(shields, strength):
    r = _protect(strength=strength)
    for s in shields:      # 편집 방해에도 얼굴 노이즈가 들어가기 '전' 사진을 넘겨야 한다
        assert np.array_equal(np.asarray(s.masks[0]), _flat(235))
    assert any("밝고 평평한 영역" in n for n in r.notes)


@pytest.mark.parametrize("kw", [dict(perceptual=False), dict(strength="low")])
def test_pipeline_uniform_noise(shields, kw):
    r = _protect(**kw)
    assert [s.masks for s in shields] == [[None], [None]]
    assert not any("밝고 평평한 영역" in n for n in r.notes)


def test_no_note_without_ai_protection():
    r = pipeline.protect(Image.fromarray(_flat(235)), Options(sign=False))
    assert not any("밝고 평평한 영역" in n for n in r.notes)


def test_cli_uniform_noise_flag(tmp_path, monkeypatch):
    seen = []
    real = cli.protect
    monkeypatch.setattr(cli, "protect",
                        lambda img, opts, key=None: (seen.append(opts.perceptual), real(img, opts, key))[1])
    src = tmp_path / "a.png"
    Image.fromarray(_flat(200)).save(src)
    base = ["protect", str(src), "-o", str(tmp_path / "o"), "--no-sign"]
    assert cli.main(base) == 0 and cli.main(base + ["--uniform-noise"]) == 0
    assert seen == [True, False]
