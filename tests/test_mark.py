import io

import cv2
import numpy as np
import pytest
from PIL import Image

from protectkit import mark

OWNER = bytes.fromhex("a1b2c3d4e5f6")


def jpeg(a, q):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "JPEG", quality=q)
    return np.asarray(Image.open(b))


@pytest.fixture(scope="module")
def marked(photo):
    return mark.embed(photo, OWNER)


def test_invisible(photo, marked):
    mse = np.mean((marked.astype(float) - photo) ** 2)
    assert 10 * np.log10(255 ** 2 / mse) > 42  # PSNR


@pytest.mark.parametrize("name,fn", [
    ("jpeg75", lambda m: jpeg(m, 75)),
    ("jpeg50", lambda m: jpeg(m, 50)),
    ("resize50+jpeg", lambda m: jpeg(cv2.resize(m, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA), 80)),
    ("resize30", lambda m: cv2.resize(m, None, fx=0.3, fy=0.3, interpolation=cv2.INTER_AREA)),
    ("brightness", lambda m: np.clip(m.astype(int) + 25, 0, 255).astype(np.uint8)),
    ("blur", lambda m: cv2.GaussianBlur(m, (0, 0), 1)),
    ("crop3", lambda m: m[38:-38, 29:-29]),
    ("crop_odd", lambda m: m[37:, 53:]),
    ("crop40+jpeg", lambda m: jpeg(m[300:-300, 200:-200], 85)),
    ("square_crop", lambda m: jpeg(m[160:1120, :], 85)),
])
def test_survives(marked, name, fn):
    d = mark.extract(fn(marked))
    assert d.found and d.owner_id == OWNER.hex(), name


def test_no_false_positive(photo):
    assert not mark.extract(photo).found
    rng = np.random.default_rng(7)
    for _ in range(20):
        r = np.clip(cv2.GaussianBlur(rng.normal(128, 50, (400, 600, 3)), (0, 0), 1.5), 0, 255).astype(np.uint8)
        assert not mark.extract(r).found
