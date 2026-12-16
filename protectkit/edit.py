"""AI 편집·딥페이크 요청 방해 (ProtectPix 엔진 확장판).

두 종류의 AI 부품을 동시에 교란한다.
1) 이미지 생성·편집 모델의 VAE 인코더 (Stable Diffusion, FLUX 계열)
   → 사진을 '회색 빈 화면'처럼 읽게 만들어, 편집 결과가 원본 인물과 동떨어지게 한다. (PhotoGuard 방식)
2) 이미지 이해 인코더 (CLIP, SigLIP 계열, 선택 시 대형 CLIP ViT-L/14 추가)
   → ChatGPT 같은 멀티모달 AI가 사진 내용을 파악할 때 쓰는 것과 같은 종류의 부품.
     원본과 전혀 다른 내용으로 인식하게 만들어, 비공개 서비스로 효과가 전이될 가능성을 높인다.

보호가 끝나면 보호에 쓰지 않은 별도 모델(CLIP ViT-B/32)로 교란도를 다시 재서
'독립 검증 점수'로 함께 돌려준다. (처음 보는 모델에 효과가 얼마나 전이되는지 보는 참고치)

필요: pip install "protectkit[edit]"
"""
from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from .ai_common import PRESETS, clamp_to, eps_map, pick_device, to_array, to_tensor
from .scoring import VERIFIER_REPO, similarity_to_score
from .targets import DEFAULT_TARGETS, TARGETS, parse_targets  # noqa: F401  (TARGETS 는 다른 모듈에서 사용)


class _VAETarget:
    kind = "vae"

    def __init__(self, repo, sub, device):
        from diffusers import AutoencoderKL
        self.repo = repo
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

    # 이름 → (모델 저장소, 정규화 평균, 표준편차)
    MODELS = {
        "clip": ("openai/clip-vit-base-patch16", (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)),
        "siglip": ("google/siglip-base-patch16-224", (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
        "clip_l": ("openai/clip-vit-large-patch14", (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)),
        "verify": (VERIFIER_REPO, (0.4815, 0.4578, 0.4082), (0.2686, 0.2613, 0.2758)),   # 독립 검증 전용
    }

    def __init__(self, name, device):
        from transformers import CLIPVisionModelWithProjection, SiglipVisionModel
        self.repo, self.mean, self.std = self.MODELS[name]
        if name == "siglip":
            self.m = SiglipVisionModel.from_pretrained(self.repo)
            self.out = lambda o: o.pooler_output
        else:
            self.m = CLIPVisionModelWithProjection.from_pretrained(self.repo)
            self.out = lambda o: o.image_embeds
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
        return similarity_to_score(F.cosine_similarity(self.embed(x), self.target).mean().item())


@dataclass
class EditResult:
    image: Image.Image
    scores: Dict[str, float]           # 대상별 교란도 0~1
    ai_view_before: Optional[Image.Image] = None
    ai_view_after: Optional[Image.Image] = None
    independent_score: Optional[float] = None   # 보호에 쓰지 않은 모델로 잰 교란도 0~1
    independent_error: Optional[str] = None     # 독립 검증 모델을 못 불러온 경우 이유


class EditShield:
    def __init__(self, targets: Sequence[str] = DEFAULT_TARGETS, device=None, seed: int = 0):
        self.device = device or pick_device()
        self.names: List[str] = list(parse_targets(targets))
        self.targets = []
        for t in self.names:
            if t == "sd":
                self.targets.append(_VAETarget("stabilityai/sd-vae-ft-mse", None, self.device))
            elif t == "flux":
                self.targets.append(_VAETarget("black-forest-labs/FLUX.1-schnell", "vae", self.device))
            elif t in ("clip", "siglip", "clip_l"):
                self.targets.append(_VisionTarget(t, self.device))
            else:
                raise ValueError(f"알 수 없는 대상: {t}")
        self.rng = random.Random(seed)
        self._verifier = None
        self._verifier_error: Optional[str] = None

    def _get_verifier(self):
        """독립 검증 모델은 처음 필요할 때 한 번만 불러온다. 실패해도 보호 자체는 계속한다."""
        if self._verifier is None and self._verifier_error is None:
            used = {getattr(t, "repo", None) for t in self.targets}
            if VERIFIER_REPO in used:
                self._verifier_error = "보호 대상과 같은 모델이라 독립 검증이 될 수 없어요"
            else:
                try:
                    self._verifier = _VisionTarget("verify", self.device)
                except Exception as e:   # 네트워크 끊김 등
                    self._verifier_error = f"{type(e).__name__}: {e}"[:200]
        return self._verifier

    def _augment(self, x):
        _, _, H, W = x.shape
        s = self.rng.uniform(0.75, 1.0)
        if s < 0.98:
            x = F.interpolate(x, size=(max(64, int(H * s) // 8 * 8), max(64, int(W * s) // 8 * 8)),
                              mode="bilinear", align_corners=False)
        return x

    def protect(self, img: Image.Image, strength: str = "medium", work_side: Optional[int] = None,
                progress: Optional[Callable[[int, int], None]] = None, steps: Optional[int] = None,
                verify: bool = True, mask_from: Optional[Image.Image] = None) -> EditResult:
        """작업 해상도에서 노이즈를 계산한 뒤 원본 해상도로 키워서 적용한다.

        verify=True 이면 보호에 쓰지 않은 별도 모델로 교란도를 다시 재서 independent_score 에 담는다.
        mask_from(노이즈를 넣기 전의 같은 크기 사진)을 주면 밝고 평평한 영역의 노이즈를 줄인다.
        """
        cfg = PRESETS[strength]
        steps = steps or cfg["steps"]
        work_side = work_side or (512 if self.device.type == "cpu" else 768)
        full = img.convert("RGB")
        if mask_from is not None and mask_from.size != full.size:
            raise ValueError(f"마스크용 사진 크기가 달라요: {mask_from.size} != {full.size}")

        def to_work(im):
            im = im.convert("RGB")
            im.thumbnail((work_side, work_side), Image.LANCZOS)
            w, h = im.size
            return im.crop((0, 0, max(64, w // 8 * 8), max(64, h // 8 * 8))), w, h

        work, w, h = to_work(full.copy())
        x = to_tensor(work, self.device)

        with torch.no_grad():
            for t in self.targets:
                t.prepare(x, x)

        eps = cfg["eps"]
        limit = eps_map(eps, x, None if mask_from is None else to_work(mask_from.copy())[0])
        alpha = max(eps / 10, 2.5 * eps / steps)
        delta = torch.zeros_like(x, requires_grad=True)
        for i in range(steps):
            xa = self._augment((x + delta).clamp(0, 1))
            loss = sum(t.loss(xa) for t in self.targets) / len(self.targets)
            loss.backward()
            with torch.no_grad():
                delta -= alpha * delta.grad.sign()
                delta.copy_(clamp_to(delta, limit))
            delta.grad.zero_()
            if progress:
                progress(i + 1, steps)

        with torch.no_grad():
            # 작업 해상도의 노이즈를 원본 크기로 확대해 적용
            xf = to_tensor(full, self.device)
            W, H = full.size
            # 작업 이미지(w x h, 8의 배수로 잘림)를 원본 비율로 확대하면 원본의 왼쪽 위 영역에 대응
            size = (round(x.shape[2] * H / h), round(x.shape[3] * W / w))
            d_full = clamp_to(F.interpolate(delta, size=size, mode="bicubic", align_corners=False),
                              F.interpolate(limit, size=size, mode="bilinear", align_corners=False))
            d_full = F.pad(d_full, (0, max(0, W - d_full.shape[3]), 0, max(0, H - d_full.shape[2])))[:, :, :H, :W]
            out = torch.round((xf + d_full).clamp(0, 1) * 255) / 255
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

            ind_score = ind_error = None
            if verify:
                ver = self._get_verifier()     # 최적화 루프에는 절대 들어가지 않음 → 진짜 '처음 보는' 모델
                if ver is not None:
                    ver.prepare(x, x)
                    ind_score = ver.score(xc)
                else:
                    ind_error = self._verifier_error
        return EditResult(out_img, scores, before, after, ind_score, ind_error)
