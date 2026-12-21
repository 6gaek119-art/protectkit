import json

import numpy as np
from PIL import Image

from protectkit import cli, proof
from protectkit.pipeline import Options, protect


def test_signature_and_tamper(tmp_path, photo):
    key = proof.load_or_create_key(tmp_path)
    cert = proof.make_cert(photo, key, "x.jpg")
    assert proof.check_signature(cert)
    bad = dict(cert, created="2000-01-01T00:00:00+00:00")
    assert not proof.check_signature(bad)
    # 같은 폴더에서 다시 불러오면 같은 키
    assert proof.pub_bytes(proof.load_or_create_key(tmp_path)) == proof.pub_bytes(key)


def test_pipeline_strips_metadata(tmp_path, photo):
    img = Image.fromarray(photo)
    exif = img.getexif()
    exif[0x0110] = "TestPhone"
    exif.get_ifd(0x8825)[1] = "N"
    exif.get_ifd(0x8825)[2] = (37.0, 33.0, 0.0)
    src = tmp_path / "p.jpg"
    img.save(src, exif=exif)
    key = proof.load_or_create_key(tmp_path / "k")
    r = protect(Image.open(src), Options(label="p.jpg"), key)
    assert any("GPS" in n for n in r.notes)
    out = tmp_path / "o.jpg"
    r.image.save(out, quality=92)
    assert len(Image.open(out).getexif()) == 0
    lines = proof.verify(Image.open(out), [r.proof], proof.owner_id_of(proof.pub_bytes(key)).hex())
    assert any("결론" in l for l in lines)


def test_cli_roundtrip(tmp_path, photo, monkeypatch, capsys):
    monkeypatch.setattr(proof, "KEY_DIR", tmp_path / "keys")
    monkeypatch.setattr(proof, "LEGACY_KEY", tmp_path / "none.pem")
    src = tmp_path / "a.png"
    Image.fromarray(photo).save(src)
    out = tmp_path / "out"
    assert cli.main(["protect", str(src), "-o", str(out)]) == 0
    assert (out / "a_protected.jpg").exists()
    cert = json.loads((out / "a.proof.json").read_text("utf-8"))
    assert proof.check_signature(cert)
    # 잘라낸 사본도 확인 가능해야 함
    crop = np.asarray(Image.open(out / "a_protected.jpg"))[50:-70, 30:-90]
    Image.fromarray(crop).save(tmp_path / "crop.jpg", quality=85)
    capsys.readouterr()
    assert cli.main(["verify", str(tmp_path / "crop.jpg"), "-p", str(out)]) == 0
    text = capsys.readouterr().out
    assert "워터마크 발견" in text and "내 키" in text


def test_verify_flipped_rotated_copy_matches_cert(tmp_path, photo):
    """좌우 반전·회전된 사본도 되돌려서 올바른 증명서와 비교해야 한다."""
    key = proof.load_or_create_key(tmp_path)
    r = protect(Image.fromarray(photo), Options(label="mine.jpg"), key)
    other = proof.make_cert(np.asarray(r.image)[:, ::-1], key, "other.jpg")  # 뒤집힌 그대로 비교하면 고르게 될 증명서
    me = proof.owner_id_of(proof.pub_bytes(key)).hex()
    copy = Image.fromarray(np.asarray(r.image)[:, ::-1].copy()).rotate(3, Image.BICUBIC)
    text = "\n".join(proof.verify(copy, [other, r.proof], me))
    assert "좌우 반전" in text and "3.0° 회전" in text
    assert "'mine.jpg'" in text and "결론" in text
