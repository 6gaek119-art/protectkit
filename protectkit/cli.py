"""명령줄: protectkit protect ... / protectkit verify ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

from PIL import Image

from . import __version__, proof
from .pipeline import Options, protect
from .targets import DEFAULT_TARGETS, OPTIONAL_TARGETS, TARGETS, parse_targets

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def _collect(paths, exts) -> List[Path]:
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += sorted(f for f in p.iterdir() if f.suffix.lower() in exts)
        elif p.is_file():
            files.append(p)
        else:
            print(f"건너뜀(없음): {p}", file=sys.stderr)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="protectkit", description="딥페이크·AI 사진 악용 방지 도구")
    ap.add_argument("--version", action="version", version=f"ProtectKit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("protect", help="사진 보호")
    p.add_argument("inputs", nargs="+")
    p.add_argument("-o", "--out-dir", default="protected")
    p.add_argument("--face", action="store_true", help="얼굴 인식 방해 (protectkit[face] 필요)")
    p.add_argument("--edit", action="store_true", help="AI 편집·딥페이크 요청 방해 (protectkit[edit] 필요)")
    p.add_argument("--all", action="store_true", help="--face --edit 모두")
    p.add_argument("--targets", default=",".join(DEFAULT_TARGETS),
                   help=f"편집 방지 대상 ({','.join(TARGETS)}), 기본 {','.join(DEFAULT_TARGETS)}")
    p.add_argument("--large", action="store_true",
                   help="대상에 " + OPTIONAL_TARGETS["clip_l"])
    p.add_argument("-s", "--strength", choices=["low", "medium", "high"], default="medium")
    p.add_argument("--max-side", type=int, default=1280)
    p.add_argument("--png", action="store_true", help="PNG 로 저장 (AI 보호를 켰다면 권장)")
    p.add_argument("--no-sign", action="store_true", help="워터마크·증명서 생략")
    p.add_argument("--no-verify", action="store_true",
                   help="독립 검증 점수 생략 (검증용 모델 약 600MB 다운로드·계산 시간 절약)")
    p.add_argument("--uniform-noise", action="store_true",
                   help="밝고 평평한 영역의 노이즈 줄이기를 끔 (노이즈가 더 보이지만 보호 효과 우선)")

    v = sub.add_parser("verify", help="의심 이미지 확인")
    v.add_argument("image")
    v.add_argument("-p", "--proofs", nargs="*", default=[], help="증명서 파일 또는 폴더")

    a = ap.parse_args(argv)

    if a.cmd == "protect":
        try:
            targets = parse_targets(a.targets + (",clip_l" if a.large else ""))
        except ValueError as e:
            ap.error(str(e))
        files = _collect(a.inputs, EXTS)
        if not files:
            ap.error("처리할 이미지가 없습니다.")
        out = Path(a.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        key = None if a.no_sign else proof.load_or_create_key()
        for f in files:
            opts = Options(face=a.face or a.all, edit=a.edit or a.all,
                           edit_targets=targets,
                           strength=a.strength, max_side=a.max_side, sign=not a.no_sign, label=f.name,
                           verify=not a.no_verify, perceptual=not a.uniform_noise)
            r = protect(Image.open(f), opts, key)
            png = a.png or opts.face or opts.edit
            dst = out / (f"{f.stem}_protected" + (".png" if png else ".jpg"))
            r.image.save(dst) if png else r.image.save(dst, quality=92)
            if r.proof:
                (out / f"{f.stem}.proof.json").write_text(json.dumps(r.proof, ensure_ascii=False, indent=2), "utf-8")
            print(f"[{f.name}] → {dst}")
            for n in r.notes:
                print("   " + n)
        return 0

    proofs = []
    for pf in _collect(a.proofs, {".json"}):
        try:
            proofs.append(json.loads(pf.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            print(f"증명서를 읽을 수 없음: {pf}", file=sys.stderr)
    mine = proof.owner_id_of(proof.pub_bytes(proof.load_or_create_key())).hex()
    for line in proof.verify(Image.open(a.image), proofs, mine):
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
