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


def rotate(a, deg, expand=False):
    return np.asarray(Image.fromarray(a).rotate(deg, Image.BICUBIC, expand=expand))


def half(a):
    return cv2.resize(a, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)


@pytest.mark.parametrize("name,fn,flipped,angle", [
    ("flip+jpeg", lambda m: jpeg(m[:, ::-1], 75), True, 0),
    ("flip+resize", lambda m: jpeg(half(m[:, ::-1]), 80), True, 0),
    ("flip+crop", lambda m: jpeg(m[300:-300, 200:-203][:, ::-1], 85), True, 0),
    ("rot+5", lambda m: jpeg(rotate(m, 5), 75), False, -5),
    ("rot-5", lambda m: jpeg(rotate(m, -5), 75), False, 5),
    ("rot-1.3", lambda m: jpeg(rotate(m, -1.3), 75), False, 1.3),
    ("rot+expand", lambda m: jpeg(rotate(m, 3, expand=True), 85), False, -3),
    ("rot+crop", lambda m: jpeg(rotate(m, 3.3)[70:-70, 90:-90], 85), False, -3.3),
    ("rot+resize", lambda m: jpeg(half(rotate(m, -4)), 85), False, 4),
    ("flip+rot", lambda m: jpeg(rotate(m[:, ::-1], 2), 75), True, -2),
])
def test_survives_flip_and_rotation(marked, name, fn, flipped, angle):
    d = mark.extract(fn(marked))
    assert d.found and d.owner_id == OWNER.hex(), name
    assert d.flipped == flipped and abs(d.angle - angle) <= 0.15, name


def test_untouched_copy_is_not_reported_as_moved(marked):
    d = mark.extract(marked)
    assert d.found and not d.flipped and d.angle == 0


def test_restore_undoes_flip_and_rotation(marked):
    moved = rotate(marked[:, ::-1], 4)
    back = mark.extract(moved).restore(moved)
    assert back.shape == marked.shape
    inner = (slice(150, -150), slice(150, -150))
    assert np.mean(np.abs(back[inner].astype(float) - marked[inner])) < 8


def test_no_false_positive_in_flip_rotation_search(photo):
    """표식 없는 사진은 회전·반전해도 해독 단계(문턱값)까지 가지 않아야 한다."""
    for img in (photo, rotate(photo, 3), photo[:, ::-1]):
        _, y = mark._luma_split(np.ascontiguousarray(img))
        assert mark._tile_search(y) == (None, None)
        assert mark._grid_search(y) == (None, None)


def test_tiny_image_does_not_crash(photo):
    assert not mark.extract(photo[:40, :50]).found


def test_no_false_positive(photo):
    assert not mark.extract(photo).found
    rng = np.random.default_rng(7)
    for _ in range(20):
        r = np.clip(cv2.GaussianBlur(rng.normal(128, 50, (400, 600, 3)), (0, 0), 1.5), 0, 255).astype(np.uint8)
        assert not mark.extract(r).found
