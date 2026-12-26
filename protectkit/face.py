"""얼굴 보호 (FaceGuard 엔진): 얼굴 인식 모델이 다른 사람으로 인식하도록 적대적 노이즈를 넣는다.
필요: pip install "protectkit[face]"
"""
from __future__ import annotations

import random
from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from facenet_pytorch import MTCNN, InceptionResnetV1
from PIL import Image

from .ai_common import PRESETS, clamp_to, eps_map, pick_device, to_array, to_tensor
from .safe_load import facenet_weights_compat

FACE = 160


class FaceShield:
    def __init__(self, device=None, seed: int = 0):
        self.device = device or pick_device()
        self.encoders = []
        # 최신 PyTorch 에서 facenet-pytorch 의 옛 형식 가중치를 읽기 위한 호환 처리 (safe_load.py 참고)
        with facenet_weights_compat():
            self.detector = MTCNN(keep_all=True, device="cpu")
            for w in ("vggface2", "casia-webface"):
                m = InceptionResnetV1(pretrained=w).eval().to(self.device)
                m.requires_grad_(False)
                self.encoders.append(m)
        self.rng = random.Random(seed)

    def detect(self, img: Image.Image) -> List[Tuple[int, int, int, int]]:
        boxes, probs = self.detector.detect(img)
        if boxes is None:
            return []
        W, H = img.size
        out = []
        for b, p in zip(boxes, probs):
            if p is None or p < 0.9:
                continue
            x1, y1, x2, y2 = max(0, int(b[0])), max(0, int(b[1])), min(W, int(round(b[2]))), min(H, int(round(b[3])))
            if x2 - x1 >= 20 and y2 - y1 >= 20:
                out.append((x1, y1, x2, y2))
        return out

    def _crop(self, x, box, jitter=0.0):
        _, _, H, W = x.shape
        x1, y1, x2, y2 = box
        if jitter:
            w, h = x2 - x1, y2 - y1
            s = 1 + self.rng.uniform(-jitter, jitter)
            cx = (x1 + x2) / 2 + self.rng.uniform(-jitter, jitter) * w
            cy = (y1 + y2) / 2 + self.rng.uniform(-jitter, jitter) * h
            w, h = w * s, h * s
            x1, x2 = int(max(0, cx - w / 2)), int(min(W, cx + w / 2))
            y1, y2 = int(max(0, cy - h / 2)), int(min(H, cy + h / 2))
        return F.interpolate(x[:, :, y1:y2, x1:x2], size=(FACE, FACE), mode="bilinear", align_corners=False)

    def _augment(self, c):
        s = self.rng.uniform(0.6, 1.0)
        if s < 0.98:
            n = max(32, int(FACE * s))
            c = F.interpolate(c, size=(n, n), mode="bilinear", align_corners=False)
            c = F.interpolate(c, size=(FACE, FACE), mode="bilinear", align_corners=False)
        return c

    @staticmethod
    def _embed(enc, c):
        return F.normalize(enc((c * 255 - 127.5) / 128.0), dim=1)

    def protect(self, img: Image.Image, strength: str = "medium",
                progress: Optional[Callable[[int, int], None]] = None, steps: Optional[int] = None,
                mask_from: Optional[Image.Image] = None):
        """(보호된 이미지, 얼굴별 유사도 리스트). 얼굴이 없으면 (원본, []).

        mask_from(노이즈를 넣기 전의 같은 크기 사진)을 주면 밝고 평평한 영역의 노이즈를 줄인다.
        """
        cfg = PRESETS[strength]
        steps = steps or cfg["steps"]
        boxes = self.detect(img)
        if not boxes:
            return img, []
        x = to_tensor(img, self.device)
        _, _, H, W = x.shape
        mask = torch.zeros_like(x[:, :1])
        for x1, y1, x2, y2 in boxes:
            mx, my = int((x2 - x1) * 0.3), int((y2 - y1) * 0.3)
            mask[..., max(0, y1 - my):min(H, y2 + my), max(0, x1 - mx):min(W, x2 + mx)] = 1
        with torch.no_grad():
            targets = [[self._embed(e, self._crop(x, b)) for b in boxes] for e in self.encoders]
        eps = cfg["eps"]
        limit = eps_map(eps, x, mask_from)
        alpha = max(eps / 10, 2.5 * eps / steps)
        delta = torch.zeros_like(x, requires_grad=True)
        for i in range(steps):
            xa = (x + delta * mask).clamp(0, 1)
            loss = x.new_zeros(())
            for enc, tg in zip(self.encoders, targets):
                for b, t in zip(boxes, tg):
                    loss = loss + F.cosine_similarity(self._embed(enc, self._augment(self._crop(xa, b, 0.1))), t).sum()
            loss.backward()
            with torch.no_grad():
                delta -= alpha * delta.grad.sign()
                delta.copy_(clamp_to(delta, limit))
            delta.grad.zero_()
            if progress:
                progress(i + 1, steps)
        with torch.no_grad():
            xa = torch.round((x + delta * mask).clamp(0, 1) * 255) / 255
            sims = []
            for j, b in enumerate(boxes):
                s = [F.cosine_similarity(self._embed(e, self._crop(xa, b)), targets[k][j]).item()
                     for k, e in enumerate(self.encoders)]
                sims.append(float(np.mean(s)))
        return Image.fromarray(to_array(xa)), sims
