"""ProtectKit 웹 화면.

내 PC:  python app.py  → http://127.0.0.1:7860
공용 서버(Hugging Face Spaces 등): 환경변수 PROTECTKIT_PUBLIC=1
  → 서명 키를 여러 사람이 공유하면 안 되므로 워터마크·증명서 기능을 끄고 보호 기능만 제공한다.
"""
import json
import os
import tempfile
import uuid
from pathlib import Path

import gradio as gr
from PIL import Image

from protectkit import __version__, batch, proof
from protectkit.pipeline import Options, has_edit, has_face, protect
from protectkit.targets import build_targets

PUBLIC = os.environ.get("PROTECTKIT_PUBLIC") == "1"
KEY = None if PUBLIC else proof.load_or_create_key()
MY_ID = None if PUBLIC else proof.owner_id_of(proof.pub_bytes(KEY)).hex()
TMP = Path(tempfile.mkdtemp(prefix="protectkit_"))
LEVELS = {"약하게 (티 거의 안 남)": "low", "보통 (추천)": "medium", "강하게 (보호 최대)": "high"}

INTRO = f"""# 🛡️ ProtectKit {__version__}
사진을 SNS에 올리기 전에 **누군가 내 사진을 ChatGPT 같은 AI에 올려 딥페이크·합성을 요청하는 것**에 대비해
여러 겹의 보호를 걸어 둡니다.

- **안전 점검**: 위치·기종 정보 제거, 해상도 축소, 얼굴 노출 경고
- **딥페이크 방해**: AI가 사진을 엉뚱하게 인식하도록 눈에 안 보이는 노이즈 삽입
- **원본 증명**: 보이지 않는 워터마크 + 전자서명 증명서 → 합성물이 퍼지면 내 원본임을 증명

⚠️ **완벽한 차단은 아닙니다.** ChatGPT·Gemini 같은 비공개 AI는 내부가 공개되지 않아, 공개된 비슷한 부품을 겨냥해 효과가
'전이'되기를 노리는 방식이에요. 어떤 서비스에서는 막히고 어떤 서비스에서는 통하지 않을 수 있습니다.
본인 사진 또는 동의를 받은 사진에만 사용하세요.
"""


def _options(label, level, use_face, use_edit, use_flux, use_large, use_verify, use_mask, use_stamp):
    targets = build_targets(flux=use_flux, large=use_large and not PUBLIC)
    return Options(face=use_face, edit=use_edit, edit_targets=targets, strength=LEVELS[level],
                   sign=not PUBLIC, label=label, verify=use_verify, perceptual=use_mask,
                   timestamp=use_stamp and not PUBLIC)


def run_protect(path, *choices, progress=gr.Progress()):
    if not path:
        raise gr.Error("사진을 먼저 올려 주세요.")
    src = Path(path)
    opts = _options(src.name, *choices)
    r = protect(Image.open(src), opts, KEY, progress=lambda f, m: progress(f, desc=m))
    lossless = opts.face or opts.edit
    img_out = TMP / (f"{src.stem}_protected" + (".png" if lossless else ".jpg"))
    r.image.save(img_out) if lossless else r.image.save(img_out, quality=92)
    proof_out = None
    if r.proof:
        proof_out = TMP / f"{src.stem}.proof.json"
        proof_out.write_text(json.dumps(r.proof, ensure_ascii=False, indent=2), encoding="utf-8")
    notes = r.notes + (["※ PNG 그대로 올리세요. 다시 저장하거나 필터를 입히면 AI 방해 효과가 약해져요."] if lossless else [])
    return (str(img_out), str(proof_out) if proof_out else None, "\n".join(notes),
            r.ai_view_before, r.ai_view_after)


def run_batch(files, *choices, progress=gr.Progress()):
    if not files:
        raise gr.Error("사진을 먼저 올려 주세요 (여러 장 선택 가능).")
    paths = [f if isinstance(f, str) else getattr(f, "name", f) for f in files]
    out = TMP / f"batch_{uuid.uuid4().hex[:8]}"   # 실행마다 따로 → 동시에 써도 섞이지 않음
    limit = batch.MAX_FILES_PUBLIC if PUBLIC else batch.MAX_FILES
    r = batch.protect_many(paths, lambda name: _options(name, *choices), KEY, out, limit=limit,
                           progress=lambda f, m: progress(f, desc=m))
    if r.zip_path is None:
        raise gr.Error("한 장도 처리하지 못했어요. 사진 파일이 맞는지 확인해 주세요.\n" + r.report[:500])
    return str(r.zip_path), r.report


def option_widgets():
    """보호 선택지 (한 장 / 여러 장 탭에서 같이 씀)."""
    level = gr.Radio(list(LEVELS), value="보통 (추천)", label="보호 강도")
    face = gr.Checkbox(label="얼굴 인식 방해" + ("" if has_face() else " (모듈 미설치)"),
                       value=has_face(), interactive=has_face())
    edit = gr.Checkbox(label="AI 편집·딥페이크 요청 방해" + ("" if has_edit() else " (모듈 미설치)"),
                       value=has_edit(), interactive=has_edit())
    flux = gr.Checkbox(label="최신 FLUX 계열까지 대비 (느림)", value=False, interactive=has_edit())
    large = gr.Checkbox(label="더 큰 이미지 이해 모델(CLIP ViT-L/14)까지 사용 (약 1.7GB, 2~3배 느림)"
                        + (" — 공용 서버에서는 꺼져 있어요" if PUBLIC else ""),
                        value=False, interactive=has_edit() and not PUBLIC)
    verify = gr.Checkbox(label="독립 검증 점수 표시 (보호에 쓰지 않은 모델로 효과 재확인)",
                         value=has_edit(), interactive=has_edit())
    can_ai = has_face() or has_edit()
    mask = gr.Checkbox(label="밝고 평평한 영역(하늘·벽·밝은 피부)은 노이즈 줄이기 — 끄면 더 보이지만 보호 효과 우선"
                       " ('약하게'에는 적용 안 됨)", value=can_ai, interactive=can_ai)
    stamp = gr.Checkbox(label="증명서에 공개 타임스탬프 붙이기 (RFC 3161) — '이 시각에 원본을 갖고 있었다'는 제3자 증거."
                        " 인터넷 필요, 타임스탬프 서버에는 증명서의 해시값만 보내요",
                        value=False, visible=not PUBLIC)
    return [level, face, edit, flux, large, verify, mask, stamp]


def run_verify(path, files):
    if not path:
        raise gr.Error("확인할 사진을 올려 주세요.")
    proofs = []
    for f in files or []:
        try:
            proofs.append(json.loads(Path(f).read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
    return "\n".join(proof.verify(Image.open(path), proofs, MY_ID))


with gr.Blocks(title="ProtectKit - 딥페이크 방지") as demo:
    gr.Markdown(INTRO + (f"\n내 소유자 ID: `{MY_ID}`" if MY_ID else
                         "\n> 공용 서버 모드: 워터마크·증명서는 PC 버전에서만 쓸 수 있어요."))
    with gr.Tab("보호하기"):
        with gr.Row():
            with gr.Column():
                inp = gr.Image(type="filepath", label="원본 사진")
                choices = option_widgets()
                btn = gr.Button("보호하기", variant="primary")
            with gr.Column():
                out_img = gr.File(label="보호된 사진 (이걸 올리세요)")
                out_proof = gr.File(label="원본 증명서 (.proof.json - 따로 보관)", visible=not PUBLIC)
                notes = gr.Textbox(label="결과", lines=10)
        with gr.Row():
            before = gr.Image(label="보호 전: AI가 읽은 모습")
            after = gr.Image(label="보호 후: AI가 읽은 모습")
        btn.click(run_protect, [inp] + choices, [out_img, out_proof, notes, before, after])
    with gr.Tab("여러 장 한꺼번에"):
        gr.Markdown(f"사진을 여러 장 골라 한 번에 보호하고, 결과를 **zip 파일 하나**로 받아요 (한 번에 최대 {batch.MAX_FILES_PUBLIC if PUBLIC else batch.MAX_FILES}장)."
                    + ("" if PUBLIC else " zip 안의 증명서 폴더는 올리지 말고 따로 보관하세요.")
                    + " AI 방해를 켜면 한 장에 수 분씩 걸릴 수 있어요.")
        with gr.Row():
            with gr.Column():
                many = gr.File(label="원본 사진들 (여러 장 선택)", file_count="multiple", file_types=["image"])
                b_choices = option_widgets()
                b_btn = gr.Button("모두 보호하기", variant="primary")
            with gr.Column():
                b_zip = gr.File(label="결과 zip (보호된 사진" + ("" if PUBLIC else " + 증명서") + ")")
                b_notes = gr.Textbox(label="결과", lines=16)
        b_btn.click(run_batch, [many] + b_choices, [b_zip, b_notes])
    if not PUBLIC:
        with gr.Tab("확인하기"):
            with gr.Row():
                with gr.Column():
                    sus = gr.Image(type="filepath", label="의심되는 사진")
                    pf = gr.File(label="내 증명서들 (.proof.json)", file_count="multiple")
                    btn2 = gr.Button("확인하기", variant="primary")
                result = gr.Textbox(label="확인 결과", lines=8)
            btn2.click(run_verify, [sus, pf], result)

if __name__ == "__main__":
    demo.queue().launch()
