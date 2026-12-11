"""편집 방해 대상 선택(대형 이미지 이해 인코더 옵션 포함) — AI 모델 없이 확인."""
import re
from pathlib import Path

import pytest
from PIL import Image

from protectkit import cli, scoring, targets

EDIT_SRC = (Path(targets.__file__).parent / "edit.py").read_text(encoding="utf-8")


def test_parse_targets_normalizes_and_dedupes():
    assert targets.parse_targets("sd, CLIP,clip-l,clip") == ("sd", "clip", "clip_l")
    assert targets.parse_targets(["siglip", "", "clip_l"]) == ("siglip", "clip_l")


@pytest.mark.parametrize("bad", ["", " , ", "sd,gpt4", "faceswap"])
def test_parse_targets_rejects(bad):
    with pytest.raises(ValueError):
        targets.parse_targets(bad)


def test_large_encoder_is_optional_not_default():
    assert "clip_l" in targets.TARGETS and "clip_l" in targets.OPTIONAL_TARGETS
    assert "clip_l" not in targets.DEFAULT_TARGETS
    assert targets.build_targets() == targets.DEFAULT_TARGETS
    assert targets.build_targets(large=True) == targets.DEFAULT_TARGETS + ("clip_l",)
    assert targets.build_targets(flux=True, large=True)[-2:] == ("flux", "clip_l")


def test_large_encoder_wired_in_edit_and_independent_of_verifier():
    repos = set(re.findall(r'"([\w.-]+/[\w.-]+)"', EDIT_SRC))
    assert "openai/clip-vit-large-patch14" in repos
    # 독립 검증 모델은 대형 옵션을 켜도 여전히 보호에 쓰이지 않아야 한다
    assert scoring.VERIFIER_REPO != "openai/clip-vit-large-patch14"
    assert '"clip_l"' in EDIT_SRC and "parse_targets" in EDIT_SRC


def test_every_target_has_a_loader():
    for name in targets.TARGETS:
        assert f'"{name}"' in EDIT_SRC, name


def _run_cli(tmp_path, photo, monkeypatch, *extra):
    seen = []
    real = cli.protect
    monkeypatch.setattr(cli, "protect",
                        lambda img, opts, key=None: (seen.append(tuple(opts.edit_targets)), real(img, opts, key))[1])
    src = tmp_path / "a.png"
    Image.fromarray(photo).save(src)
    rc = cli.main(["protect", str(src), "-o", str(tmp_path / "o"), "--no-sign", *extra])
    return rc, seen


def test_cli_large_flag_adds_clip_l(tmp_path, photo, monkeypatch):
    assert _run_cli(tmp_path, photo, monkeypatch)[1] == [targets.DEFAULT_TARGETS]
    assert _run_cli(tmp_path, photo, monkeypatch, "--large")[1] == [targets.DEFAULT_TARGETS + ("clip_l",)]
    assert _run_cli(tmp_path, photo, monkeypatch, "--targets", "clip_l,sd")[1] == [("clip_l", "sd")]


def test_cli_rejects_unknown_target(tmp_path, photo, monkeypatch, capsys):
    with pytest.raises(SystemExit) as e:
        _run_cli(tmp_path, photo, monkeypatch, "--targets", "sd,nope")
    assert e.value.code == 2
    assert "알 수 없는 대상" in capsys.readouterr().err
