"""여러 장 한꺼번에 보호하고 결과를 zip 하나로 묶기 (웹 화면 '여러 장 한꺼번에' 탭에서 사용).

웹 화면(gradio)과 분리해 두어 gradio 없이도 테스트할 수 있다.
"""
from __future__ import annotations

import json
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Set, Tuple

from PIL import Image

from .pipeline import Options, protect

MAX_FILES = 50          # 내 PC
MAX_FILES_PUBLIC = 10   # 공용 서버: 여러 사람이 같이 쓰므로 한 번에 적게
IMAGE_DIR = "보호된_사진"
PROOF_DIR = "증명서_따로보관"
REPORT = "결과.txt"


@dataclass
class BatchResult:
    zip_path: Optional[Path]                 # 성공한 사진이 하나도 없으면 None
    ok: List[str] = field(default_factory=list)
    failed: List[Tuple[str, str]] = field(default_factory=list)   # (파일 이름, 이유)
    skipped: List[str] = field(default_factory=list)              # 개수 제한으로 처리하지 않은 파일
    report: str = ""


def _unique(stem: str, used: Set[str]) -> str:
    """같은 이름의 사진이 여러 장이어도 결과 파일이 서로 덮어쓰지 않도록 _2, _3 을 붙인다."""
    name, n = stem, 1
    while name.lower() in used:
        n += 1
        name = f"{stem}_{n}"
    used.add(name.lower())
    return name


def protect_many(paths: Sequence[str | Path], make_opts: Callable[[str], Options], key, out_dir: Path,
                 limit: int = MAX_FILES,
                 progress: Optional[Callable[[float, str], None]] = None) -> BatchResult:
    """사진 여러 장을 차례로 보호하고, 보호된 사진·증명서·결과 안내를 zip 하나로 묶는다.

    한 장이 실패해도 나머지는 계속 처리하고, 실패한 사진과 이유를 결과에 적는다.
    make_opts(파일 이름) 는 사진마다 쓸 Options 를 돌려준다.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = [Path(p) for p in paths]
    todo, skipped = paths[:limit], [p.name for p in paths[limit:]]
    res = BatchResult(None, skipped=skipped)
    lines: List[str] = []
    used: Set[str] = set()
    n = len(todo)
    zpath = out_dir / "protectkit_결과.zip"

    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for i, src in enumerate(todo):
            name = src.name   # 폴더 경로는 버리고 파일 이름만 쓴다
            if progress:
                progress(i / n, f"{i + 1}/{n} {name}")

            def sub(f, m, i=i, name=name):
                if progress:
                    progress((i + f) / n, f"{i + 1}/{n} {name}: {m}")

            opts = make_opts(name)
            try:
                with Image.open(src) as im:
                    r = protect(im, opts, key, progress=sub)
            except Exception as e:  # 손상된 파일·지원하지 않는 형식 등: 이 사진만 건너뛰고 계속
                reason = str(e).strip() or type(e).__name__
                res.failed.append((name, reason))
                lines += [f"[{name}] ❌ 처리하지 못했어요: {reason}", ""]
                continue
            stem = _unique(Path(name).stem, used)
            lossless = opts.face or opts.edit
            img_name = f"{stem}_protected" + (".png" if lossless else ".jpg")
            dst = out_dir / img_name
            r.image.save(dst) if lossless else r.image.save(dst, quality=92)
            z.write(dst, f"{IMAGE_DIR}/{img_name}")
            saved = [f"{IMAGE_DIR}/{img_name}"]
            if r.proof:
                pname = f"{stem}.proof.json"
                z.writestr(f"{PROOF_DIR}/{pname}", json.dumps(r.proof, ensure_ascii=False, indent=2))
                saved.append(f"{PROOF_DIR}/{pname}")
            res.ok.append(name)
            lines.append(f"[{name}] → " + ", ".join(saved))
            lines += ["   " + x for x in r.notes] + [""]

        title = f"ProtectKit 여러 장 보호 결과: 성공 {len(res.ok)}장, 실패 {len(res.failed)}장"
        if skipped:
            title += f", 개수 제한으로 건너뜀 {len(skipped)}장"
        head = [title, ""]
        if skipped:
            head += [f"⚠️ 한 번에 최대 {limit}장까지 처리해요. 건너뛴 사진: " + ", ".join(skipped), ""]
        tail = [f"※ '{IMAGE_DIR}' 폴더의 사진을 올리세요. AI 방해를 켰다면 PNG 그대로 올려야 효과가 유지돼요."]
        if any(f.endswith(".proof.json") for f in z.namelist()):
            tail.append(f"※ '{PROOF_DIR}' 폴더의 증명서는 올리지 말고 따로 보관하세요. 나중에 '확인하기'에 씁니다.")
        res.report = "\n".join(head + lines + tail)
        z.writestr(REPORT, res.report)

    if res.ok:
        res.zip_path = zpath
    else:
        zpath.unlink(missing_ok=True)
    if progress:
        progress(1.0, "완료")
    return res
