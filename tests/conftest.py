import cv2
import numpy as np
import pytest


@pytest.fixture(scope="session")
def photo():
    """실제 사진과 비슷한 통계를 가진 합성 테스트 이미지 (사람 사진 아님)."""
    rng = np.random.default_rng(1)
    H, W = 1280, 960
    yy, xx = np.mgrid[0:H, 0:W]
    img = np.stack([xx / W * 200 + 30, yy / H * 180 + 40, (xx + yy) / (H + W) * 150 + 60], -1)
    for _ in range(40):
        c = (int(rng.integers(0, W)), int(rng.integers(0, H)))
        cv2.circle(img, c, int(rng.integers(20, 200)), tuple(float(v) for v in rng.integers(0, 255, 3)), -1)
    img = cv2.GaussianBlur(img, (0, 0), 3) + rng.normal(0, 6, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)
