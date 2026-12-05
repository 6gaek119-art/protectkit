"""Hugging Face Space 배포 스크립트 (GitHub Actions 에서 실행).

공용 서버이므로 PROTECTKIT_PUBLIC=1 로 실행되어 워터마크·증명서 기능은 꺼진다.
"""
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]
space = os.environ["HF_SPACE"]
api = HfApi(token=os.environ["HF_TOKEN"])

api.create_repo(space, repo_type="space", space_sdk="gradio", exist_ok=True)
api.add_space_variable(space, "PROTECTKIT_PUBLIC", "1")

with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    shutil.copytree(ROOT / "protectkit", t / "protectkit")
    shutil.copy(ROOT / "app.py", t / "app.py")
    shutil.copy(ROOT / "LICENSE", t / "LICENSE")
    (t / "requirements.txt").write_text(
        "--extra-index-url https://download.pytorch.org/whl/cpu\n"
        "numpy\nPillow\nopencv-python-headless\ncryptography\n"
        "torch>=2.1\nfacenet-pytorch==2.6.0\ndiffusers>=0.30\ntransformers>=4.44\naccelerate\n",
        encoding="utf-8",
    )
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    front = (
        "---\ntitle: ProtectKit\nemoji: 🛡️\ncolorFrom: blue\ncolorTo: indigo\n"
        "sdk: gradio\napp_file: app.py\npinned: false\nlicense: mit\n---\n\n"
    )
    (t / "README.md").write_text(front + readme, encoding="utf-8")
    api.upload_folder(folder_path=str(t), repo_id=space, repo_type="space",
                      commit_message="Deploy from GitHub release")
print("Deployed to https://huggingface.co/spaces/" + space)
