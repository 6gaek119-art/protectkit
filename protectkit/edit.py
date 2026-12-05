"""AI 편집·딥페이크 요청 방해 (ProtectPix 엔진 확장판).

두 종류의 AI 부품을 동시에 교란한다.
1) 이미지 생성·편집 모델의 VAE 인코더 (Stable Diffusion, FLUX 계열)
   → 사진을 '회색 빈 화면'처럼 읽게 만들어, 편집 결과가 원본 인물과 동떨어지게 한다. (PhotoGuard 방식)
2) 이미지 이해 인코더 (CLIP, SigLIP 계열)
   → ChatGPT 같은 멀티모달 AI가 사진 내용을 파악할 때 쓰는 것과 같은 종류의 부품.
     원본과 전혀 다른 내용으로 인식하게 만들어, 비공개 서비스로 효과가 전이될 가능성을 높인다.

필요: pip install "protectkit[edit]"
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from .ai_common import PRESETS, pick_device, to_array, to_tensor

TARGETS = {
    "sd": "Stable Diffusion 인코더",
    "flux": "FLUX 인코더",
    "clip": "CLIP 이미지 이해 인코더",
    "siglip": "SigLIP 이미지 이해 인코더",
}
DEFAULT_TARGETS = ("sd", "clip", "siglip")   # 'ChatGPT 등 대비' 기본 조합


class _VAETarget:
    kind = "vae"

    def __init__(self, repo, sub, device):
        from diffusers import AutoencoderKL
        kw = {"subfolder": sub} if sub else {}
        self.m = AutoencoderKL.from_pretrained(repo, **kw).eval().to(device)
        self.m.requires_grad_(False)

    def encode(self, x):
        return self.m.encode(x * 2 - 1).latent_dist.mean

    def prepare(self, x, x0):
        gray = torch.full((1, 3, 64, 64), 0.5, device=x0.device)
        self.target = self.encode(gray).mean(dim=(2, 3), keepdim=True)
        z = self.encode(x0)
        self.base = F.mse_loss(z, self.target.expand_as(z)).item() + 1e-8

    def loss(self, x):
        z = self.encode(x)
        return F.mse_loss(z, self.target.expand_as(z)) / self.base   # 1 → 0 으로 줄이기

    def score(self, x):
        return max(0.0, 1.0 - self.loss(x).item())                 # 교란도 (높을수록 강함)

    def view(self, x):
        return (self.m.decode(self.encode(x)).sample + 1) / 2


class _VisionTarget:
    kind = "vision"

    def __init__(self, name, device):
        from transformers import CLIPVisionModelWithProjection, SiglipVisionModel
        if name == "clip":
            self.m = CLIPVisionModelWithProjection.from_pretrained("openai/clip-vit-base-patch16")
            self.mean, self.std = (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)
            self.out = lambda o: o.image_embeds
        else:
            self.m = SiglipVisionModel.from_pretrained("google/siglip-base-patch16-224")
            self.mean, self.std = (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)
            self.out = lambda o: o.pooler_output
        self.m = self.m.eval().to(device)
        self.m.requires_grad_(False)
        self.mean_t = torch.tensor(self.mean, device=device).view(1, 3, 1, 1)
        self.std_t = torch.tensor(self.std, device=device).view(1, 3, 1, 1)

    def embed(self, x):
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False, antialias=True)
        return F.normalize(self.out(self.m(pixel_values=(x - self.mean_t) / self.std_t)), dim=-1)

    def prepare(self, x, x0):
        self.target = self.embed(x0)

    def loss(self, x):
        return (F.cosine_similarity(self.embed(x), self.target).mean() + 1) / 2   # 원본과의 유사도 줄이기

    def score(self, x):
        sim = F.cosine_similarity(self.embed(x), self.target).mean().item()
        return max(0.0, min(1.0, 1.0 - sim))


@dataclass
class EditResult:
    image: Image.Image
    scores: Dict[str, float]           # 대상별 교란도 0~1
    ai_view_before: Optional[Image.Image] = None
    ai_view_after: Optional[Image.Image] = None


class EditShield:
    def __init__(self, targets: Sequence[str] = DEFAULT_TARGETS, device=None, seed: int = 0):
        self.device = device or pick_device()
        self.names: List[str] = list(targets)
        self.targets = []
        for t in self.names:
            if t == "sd":
                self.targets.append(_VAETarget("stabilityai/sd-vae-ft-mse", None, self.device))
            elif t == "flux":
                self.targets.append(_VAETarget("black-forest-labs/FLUX.1-schnell", "vae", self.device))
            elif t in ("clip", "siglip"):
                self.targets.append(_VisionTarget(t, self.device))
            else:
                raise ValueError(f"알 수 없는 대상: {t}")
        self.rng = random.Random(seed)

    def _augment(self, x):
        _, _, H, W = x.shape
        s = self.rng.uniform(0.75, 1.0)
        if s < 0.98:
            x = F.interpolate(x, size=(max(64, int(H * s) // 8 * 8), max(64, int(W * s) // 8 * 8)),
                              mode="bilinear", align_corners=False)
        return x

    def protect(self, img: Image.Image, strength: str = "medium", work_side: Optional[int] = None,
                progress: Optional[Callable[[int, int], None]] = None, steps: Optional[int] = None) -> EditResult:
        """작업 해상도에서 노이즈를 계산한 뒤 원본 해상도로 키워서 적용한다."""
        cfg = PRESETS[strength]
        steps = steps or cfg["steps"]
        work_side = work_side or (512 if self.device.type == "cpu" else 768)
        full = img.convert("RGB")
        work = full.copy()
        work.thumbnail((work_side, work_side), Image.LANCZOS)
        w, h = work.size
        work = work.crop((0, 0, max(64, w // 8 * 8), max(64, h // 8 * 8)))
        x = to_tensor(work, self.device)

        with torch.no_grad():
            for t in self.targets:
                t.prepare(x, x)

        eps = cfg["eps"]
        alpha = max(eps / 10, 2.5 * eps / steps)
        delta = torch.zeros_like(x, requires_grad=True)
        for i in range(steps):
            xa = self._augment((x + delta).clamp(0, 1))
            loss = sum(t.loss(xa) for t in self.targets) / len(self.targets)
            loss.backward()
            with torch.no_grad():
                delta -= alpha * delta.grad.sign()
                delta.clamp_(-eps, eps)
            delta.grad.zero_()
            if progress:
                progress(i + 1, steps)

        with torch.no_grad():
            # 작업 해상도의 노이즈를 원본 크기로 확대해 적용
            xf = to_tensor(full, self.device)
            W, H = full.size
            # 작업 이미지(w x h, 8의 배수로 잘림)를 원본 비율로 확대하면 원본의 왼쪽 위 영역에 대응
            d_full = F.interpolate(delta, size=(round(x.shape[2] * H / h), round(x.shape[3] * W / w)),
                                   mode="bicubic", align_corners=False)
            d_full = F.pad(d_full, (0, max(0, W - d_full.shape[3]), 0, max(0, H - d_full.shape[2])))[:, :, :H, :W]
            out = torch.round((xf + d_full.clamp(-eps, eps)).clamp(0, 1) * 255) / 255
            out_img = Image.fromarray(to_array(out))

            # 실제 결과물을 다시 작업 해상도로 줄여 평가
            chk = out_img.copy()
            chk.thumbnail((work_side, work_side), Image.LANCZOS)
            xc = to_tensor(chk.crop((0, 0, x.shape[3], x.shape[2])), self.device)
            scores = {n: t.score(xc) for n, t in zip(self.names, self.targets)}
            vae = next((t for t in self.targets if t.kind == "vae"), None)
            before = after = None
            if vae is not None:
                before = Image.fromarray(to_array(vae.view(x)))
                after = Image.fromarray(to_array(vae.view(xc)))
        return EditResult(out_img, scores, before, after)
