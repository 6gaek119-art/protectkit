import io
import json
import zipfile

import numpy as np
from PIL import Image

from protectkit import batch, proof
from protectkit.pipeline import Options


def _save(path, arr, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, **kw)
    return path


def test_zip_has_images_proofs_and_report(tmp_path, photo):
    key = proof.load_or_create_key(tmp_path / "k")
    small = photo[::2, ::2].copy()
    a = _save(tmp_path / "in" / "a.jpg", small, quality=95)
    # 다른 폴더의 같은 이름 사진: 결과가 서로 덮어쓰면 안 됨
    b = _save(tmp_path / "in2" / "a.jpg", small[:, ::-1].copy(), quality=95)
    c = _save(tmp_path / "in" / "c.png", small)
    seen = []
    r = batch.protect_many([a, b, c], lambda n: Options(label=n), key, tmp_path / "out",
                           progress=lambda f, m: seen.append(f))
    assert r.ok == ["a.jpg", "a.jpg", "c.png"] and not r.failed and not r.skipped
    assert seen[-1] == 1.0 and all(0 <= f <= 1 for f in seen)
    with zipfile.ZipFile(r.zip_path) as z:
        names = set(z.namelist())
        assert {f"{batch.IMAGE_DIR}/a_protected.jpg", f"{batch.IMAGE_DIR}/a_2_protected.jpg",
                f"{batch.IMAGE_DIR}/c_protected.jpg", f"{batch.PROOF_DIR}/a.proof.json",
                f"{batch.PROOF_DIR}/a_2.proof.json", f"{batch.PROOF_DIR}/c.proof.json", batch.REPORT} <= names
        report = z.read(batch.REPORT).decode("utf-8")
        assert "성공 3장" in report and "따로 보관" in report
        cert = json.loads(z.read(f"{batch.PROOF_DIR}/a_2.proof.json"))
        assert proof.check_signature(cert) and cert["label"] == "a.jpg"
        img = Image.open(io.BytesIO(z.read(f"{batch.IMAGE_DIR}/a_2_protected.jpg")))
    # zip 에서 꺼낸 사진을 그 사진의 증명서로 확인할 수 있어야 함
    me = proof.owner_id_of(proof.pub_bytes(key)).hex()
    text = "\n".join(proof.verify(img, [cert], me))
    assert "워터마크 발견" in text and "내 키" in text


def test_broken_file_does_not_stop_others(tmp_path, photo):
    key = proof.load_or_create_key(tmp_path / "k")
    bad = tmp_path / "broken.jpg"
    bad.write_bytes(b"not an image")
    good = _save(tmp_path / "ok.png", photo[::2, ::2].copy())
    r = batch.protect_many([bad, good], lambda n: Options(label=n), key, tmp_path / "out")
    assert r.ok == ["ok.png"]
    assert [n for n, _ in r.failed] == ["broken.jpg"]
    assert "broken.jpg" in r.report and "처리하지 못했어요" in r.report
    with zipfile.ZipFile(r.zip_path) as z:
        assert not any("broken" in n for n in z.namelist())


def test_all_failed_gives_no_zip(tmp_path):
    bad = tmp_path / "x.jpg"
    bad.write_bytes(b"\x00" * 10)
    r = batch.protect_many([bad], lambda n: Options(label=n, sign=False), None, tmp_path / "out")
    assert r.zip_path is None and not r.ok and len(r.failed) == 1
    assert not list((tmp_path / "out").glob("*.zip"))


def test_limit_and_public_mode_without_proofs(tmp_path, photo):
    tiny = photo[::8, ::8].copy()
    files = [_save(tmp_path / f"p{i}.png", tiny) for i in range(4)]
    r = batch.protect_many(files, lambda n: Options(label=n, sign=False), None, tmp_path / "out", limit=2)
    assert r.ok == ["p0.png", "p1.png"] and r.skipped == ["p2.png", "p3.png"]
    assert "최대 2장" in r.report and "p3.png" in r.report
    with zipfile.ZipFile(r.zip_path) as z:
        names = z.namelist()
    assert not any(n.endswith(".proof.json") for n in names)   # 서명을 끄면 증명서 없음
    assert "따로 보관" not in r.report


def test_unique_names_case_insensitive():
    used = set()
    assert [batch._unique(s, used) for s in ["IMG", "img", "IMG", "img_2"]] == ["IMG", "img_2", "IMG_3", "img_2_2"]
