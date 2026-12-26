"""facenet 가중치 호환 로더: 신뢰할 수 있는 파일만 weights_only=False 로 다시 읽는지 (torch 없이 확인)."""
import pickle

import pytest

from protectkit.safe_load import is_trusted_weight_file, make_compat_loader


class FakeLoad:
    """weights_only=True 이면 옛 형식처럼 실패하는 가짜 torch.load."""

    def __init__(self, legacy=True):
        self.legacy = legacy
        self.calls = []

    def __call__(self, f, *args, weights_only=None, **kwargs):
        self.calls.append(weights_only)
        if weights_only and self.legacy:
            raise pickle.UnpicklingError("Cannot use weights_only=True with a legacy checkpoint")
        return {"ok": True, "weights_only": weights_only}


def test_trusted_paths(tmp_path):
    pkg = tmp_path / "site-packages" / "facenet_pytorch"
    (pkg / "data").mkdir(parents=True)
    ck = tmp_path / "torch" / "checkpoints"
    ck.mkdir(parents=True)
    assert is_trusted_weight_file(str(pkg / "data" / "pnet.pt"), [str(pkg)])
    assert is_trusted_weight_file(ck / "20180402-114759-vggface2.pt", [str(pkg)])
    assert is_trusted_weight_file(ck / "20180408-102900-casia-webface.pt", [str(pkg)])
    # 이름이 같아도 checkpoints 폴더가 아니면, 또는 모르는 이름이면 신뢰하지 않음
    assert not is_trusted_weight_file(tmp_path / "20180402-114759-vggface2.pt", [str(pkg)])
    assert not is_trusted_weight_file(ck / "other.pt", [str(pkg)])
    # 패키지 폴더 이름으로 시작하지만 다른 폴더
    assert not is_trusted_weight_file(str(tmp_path / "site-packages" / "facenet_pytorch_evil" / "x.pt"), [str(pkg)])
    # ../ 로 빠져나가는 경로
    assert not is_trusted_weight_file(str(pkg / ".." / "evil.pt"), [str(pkg)])
    # 파일 객체 등 경로가 아닌 입력은 신뢰하지 않음
    assert not is_trusted_weight_file(object(), [str(pkg)])


def test_safe_first_then_fallback_for_trusted(tmp_path):
    pkg = tmp_path / "facenet_pytorch"
    pkg.mkdir()
    fake = FakeLoad(legacy=True)
    load = make_compat_loader(fake, [str(pkg)])
    out = load(str(pkg / "data" / "onet.pt"))
    assert out["weights_only"] is False
    assert fake.calls == [True, False]       # 항상 안전한 방식부터 시도


def test_untrusted_legacy_file_still_fails(tmp_path):
    fake = FakeLoad(legacy=True)
    load = make_compat_loader(fake, [str(tmp_path / "facenet_pytorch")])
    with pytest.raises(pickle.UnpicklingError):
        load(str(tmp_path / "downloads" / "unknown.pt"))
    assert fake.calls == [True]              # 신뢰하지 않는 파일은 다시 읽지 않음


def test_modern_file_uses_weights_only(tmp_path):
    fake = FakeLoad(legacy=False)
    load = make_compat_loader(fake, [str(tmp_path)])
    assert load(str(tmp_path / "a.pt"))["weights_only"] is True
    assert fake.calls == [True]


def test_explicit_weights_only_is_respected(tmp_path):
    fake = FakeLoad(legacy=False)
    load = make_compat_loader(fake, [str(tmp_path)])
    load(str(tmp_path / "a.pt"), weights_only=False)
    assert fake.calls == [False]
