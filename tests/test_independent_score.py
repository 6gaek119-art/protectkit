"""독립 검증 점수: 점수 해석·안내 문구·파이프라인 연결 (AI 모델 없이 확인)."""
from types import SimpleNamespace

import pytest
from PIL import Image

from protectkit import cli, pipeline, scoring
from protectkit.pipeline import Options


def test_similarity_to_score_clamped():
    assert scoring.similarity_to_score(1.0) == 0.0
    assert scoring.similarity_to_score(0.6) == pytest.approx(0.4)
    assert scoring.similarity_to_score(-0.5) == 1.0
    assert scoring.similarity_to_score(1.2) == 0.0


def test_verdict_thresholds():
    assert scoring.verdict(0.7) == "강함"
    assert scoring.verdict(0.3) == "보통"
    assert scoring.verdict(0.1) == "약함"


def test_verifier_is_not_a_protection_target():
    # 독립 검증 모델은 보호(최적화)에 쓰는 모델과 달라야 의미가 있다
    import re
    from pathlib import Path
    src = (Path(pipeline.__file__).parent / "edit.py").read_text(encoding="utf-8")
    protect_repos = set(re.findall(r'"([\w.-]+/[\w.-]+)"', src))
    assert {"openai/clip-vit-base-patch16", "google/siglip-base-patch16-224"} <= protect_repos
    assert scoring.VERIFIER_REPO not in protect_repos
    assert "VERIFIER_REPO" in src


def test_independent_notes_honest_wording():
    lines = scoring.independent_notes(0.18)
    text = "\n".join(lines)
    assert "독립 검증 점수 18%" in text and "약함" in text
    assert scoring.VERIFIER_LABEL in text
    assert "보장하지는 않아요" in text          # 한계 고지 유지
    assert scoring.independent_notes(None) == []
    err = scoring.independent_notes(None, "OSError: offline")
    assert len(err) == 1 and "생략" in err[0] and "offline" in err[0]


class _FakeShield:
    def __init__(self, score=0.22, error=None):
        self.score, self.error, self.calls = score, error, []

    def protect(self, img, strength, progress=None, verify=True, mask_from=None):
        self.calls.append(verify)
        return SimpleNamespace(image=img, scores={"clip": 0.6}, ai_view_before=None, ai_view_after=None,
                               independent_score=self.score if verify else None,
                               independent_error=self.error if verify else None)


@pytest.fixture
def fake_edit(monkeypatch):
    shield = _FakeShield()
    monkeypatch.setattr(pipeline, "has_edit", lambda: True)
    monkeypatch.setattr(pipeline, "_edit_shield", lambda targets: shield)
    monkeypatch.setitem(__import__("sys").modules, "protectkit.edit",
                        SimpleNamespace(TARGETS={"clip": "CLIP 이미지 이해 인코더"}))
    return shield


def test_pipeline_shows_independent_score(fake_edit, photo):
    r = pipeline.protect(Image.fromarray(photo), Options(edit=True, sign=False))
    assert fake_edit.calls == [True]
    assert any("CLIP 이미지 이해 인코더 교란도 60%" in n for n in r.notes)
    assert any("독립 검증 점수 22%" in n for n in r.notes)


def test_pipeline_verify_off(fake_edit, photo):
    r = pipeline.protect(Image.fromarray(photo), Options(edit=True, sign=False, verify=False))
    assert fake_edit.calls == [False]
    assert not any("독립 검증" in n for n in r.notes)


def test_pipeline_verifier_failure_is_reported(fake_edit, photo):
    fake_edit.score, fake_edit.error = None, "OSError: offline"
    r = pipeline.protect(Image.fromarray(photo), Options(edit=True, sign=False))
    assert any("독립 검증" in n and "생략" in n for n in r.notes)


def test_cli_no_verify_flag(tmp_path, photo, monkeypatch):
    seen = []
    real = cli.protect
    monkeypatch.setattr(cli, "protect", lambda img, opts, key=None: (seen.append(opts.verify), real(img, opts, key))[1])
    src = tmp_path / "a.png"
    Image.fromarray(photo).save(src)
    assert cli.main(["protect", str(src), "-o", str(tmp_path / "o"), "--no-sign"]) == 0
    assert cli.main(["protect", str(src), "-o", str(tmp_path / "o"), "--no-sign", "--no-verify"]) == 0
    assert seen == [True, False]
