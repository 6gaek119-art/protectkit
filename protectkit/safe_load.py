"""얼굴 인식 모델(facenet-pytorch) 가중치 불러오기 호환 처리.

PyTorch 2.6 부터 torch.load 기본값이 weights_only=True 로 바뀌었고, 최신 버전은
facenet-pytorch 2.6.0 에 들어 있는 옛 형식(zip 이 아닌) 가중치 파일을 그 방식으로 읽지 못한다.

안전을 위해 항상 weights_only=True 로 먼저 시도하고, 실패했을 때만 그리고 **신뢰할 수 있는 파일**
(설치된 facenet_pytorch 패키지 안에 함께 배포된 파일, 또는 facenet-pytorch 가 공식 릴리스에서
내려받는 이름이 정해진 사전학습 가중치)일 때만 weights_only=False 로 다시 읽는다.
그 밖의 파일은 원래 오류를 그대로 낸다.
"""
from __future__ import annotations

import os
import pickle
import threading
from contextlib import contextmanager
from typing import Callable, Iterable

# facenet-pytorch 가 torch 캐시의 checkpoints 폴더에 내려받는 사전학습 가중치 파일 이름
FACENET_PRETRAINED_FILES = frozenset({
    "20180402-114759-vggface2.pt",
    "20180408-102900-casia-webface.pt",
})

_lock = threading.Lock()


def _real(path: str) -> str:
    return os.path.normcase(os.path.realpath(path))


def is_trusted_weight_file(f, trusted_dirs: Iterable[str],
                           trusted_names: Iterable[str] = FACENET_PRETRAINED_FILES) -> bool:
    """f 가 신뢰할 수 있는 가중치 파일 경로인지. 파일 객체·바이트 등 경로가 아닌 것은 신뢰하지 않는다."""
    if not isinstance(f, (str, os.PathLike)):
        return False
    p = _real(os.fspath(f))
    for d in trusted_dirs:
        d = _real(d)
        try:
            if os.path.commonpath([p, d]) == d:
                return True
        except ValueError:                    # 윈도우에서 드라이브가 다른 경우
            continue
    names = set(trusted_names)
    return os.path.basename(p) in names and os.path.basename(os.path.dirname(p)) == "checkpoints"


def make_compat_loader(orig_load: Callable, trusted_dirs: Iterable[str],
                       trusted_names: Iterable[str] = FACENET_PRETRAINED_FILES) -> Callable:
    """torch.load 를 감싸, 신뢰할 수 있는 옛 형식 파일만 weights_only=False 로 다시 읽는 함수를 만든다."""
    trusted_dirs = list(trusted_dirs)
    trusted_names = frozenset(trusted_names)

    def load(f, *args, **kwargs):
        if "weights_only" in kwargs:          # 호출한 쪽이 직접 정했으면 그대로 따른다
            return orig_load(f, *args, **kwargs)
        try:
            return orig_load(f, *args, weights_only=True, **kwargs)
        except pickle.UnpicklingError:
            if not is_trusted_weight_file(f, trusted_dirs, trusted_names):
                raise
            return orig_load(f, *args, weights_only=False, **kwargs)

    return load


def facenet_package_dir() -> str:
    import facenet_pytorch
    return os.path.dirname(os.path.abspath(facenet_pytorch.__file__))


@contextmanager
def facenet_weights_compat():
    """이 블록 안에서 만드는 facenet-pytorch 모델이 최신 PyTorch 에서도 가중치를 읽을 수 있게 한다."""
    import torch
    with _lock:
        orig = torch.load
        torch.load = make_compat_loader(orig, [facenet_package_dir()])
        try:
            yield
        finally:
            torch.load = orig
