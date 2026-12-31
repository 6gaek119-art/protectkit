"""RFC 3161 공개 타임스탬프: 인터넷 없이 가짜 TSA(테스트 안에서 만든 인증서)로 확인."""
import base64
import datetime as dt
import json
import shutil
import subprocess

import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from PIL import Image

from protectkit import cli, proof
from protectkit import timestamp as tsa
from protectkit.pipeline import Options, protect, stamp_note
from protectkit.timestamp import der_int, der_null, der_octets, der_oid, der_seq, der_set, tlv

GEN_TIME = dt.datetime(2026, 12, 31, 5, 18, 0, 250000, tzinfo=dt.timezone.utc)


class FakeTSA:
    """RFC 3161 응답을 만드는 테스트용 TSA. 요청을 그대로 받아 서명한 토큰을 돌려준다."""

    def __init__(self, kind="rsa"):
        self.kind = kind
        self.key = rsa.generate_private_key(65537, 2048) if kind == "rsa" else ec.generate_private_key(ec.SECP256R1())
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "ProtectKit Test TSA")])
        now = dt.datetime(2026, 1, 1, tzinfo=dt.timezone.utc)
        self.cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name)
                     .public_key(self.key.public_key()).serial_number(4242)
                     .not_valid_before(now).not_valid_after(now + dt.timedelta(days=3650))
                     .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.TIME_STAMPING]), critical=True)
                     .sign(self.key, hashes.SHA256()))
        self.status = 0
        self.nonce_shift = 0
        self.digest_override = None
        self.include_cert = True
        self.calls = 0

    def token(self, digest, nonce):
        gen = tlv(0x18, GEN_TIME.strftime("%Y%m%d%H%M%S.%f")[:-3].encode() + b"Z")
        tst = der_seq(der_int(1), der_oid("1.2.3.4.1"), tsa.message_imprint(digest), der_int(777), gen,
                      der_seq(der_int(1)), *([der_int(nonce)] if nonce is not None else []))
        attrs = der_set(
            der_seq(der_oid("1.2.840.113549.1.9.3"), der_set(der_oid(tsa.OID_TST_INFO))),
            der_seq(der_oid(tsa.OID_MESSAGE_DIGEST), der_set(der_octets(tsa.sha256(tst)))),
        )
        if self.kind == "rsa":
            sig = self.key.sign(attrs, padding.PKCS1v15(), hashes.SHA256())
            sig_alg = der_seq(der_oid("1.2.840.113549.1.1.11"), der_null())
        else:
            sig = self.key.sign(attrs, ec.ECDSA(hashes.SHA256()))
            sig_alg = der_seq(der_oid("1.2.840.10045.4.3.2"))
        sid = der_seq(self.cert.issuer.public_bytes(), der_int(self.cert.serial_number))
        si = der_seq(der_int(1), sid, der_seq(der_oid(tsa.SHA256), der_null()), b"\xa0" + attrs[1:], sig_alg,
                     der_octets(sig))
        certs = [tlv(0xA0, self.cert.public_bytes(serialization.Encoding.DER))] if self.include_cert else []
        sd = der_seq(der_int(3), der_set(der_seq(der_oid(tsa.SHA256), der_null())),
                     der_seq(der_oid(tsa.OID_TST_INFO), tlv(0xA0, der_octets(tst))), *certs, der_set(si))
        return der_seq(der_oid(tsa.OID_SIGNED_DATA), tlv(0xA0, sd))

    def __call__(self, url, body, timeout):
        self.calls += 1
        req = tsa.parse(body).children()
        assert tsa.read_int(req[0]) == 1
        mi = req[1].children()
        assert tsa.read_oid(mi[0].children()[0]) == tsa.SHA256
        digest = self.digest_override or mi[1].body
        nonce = tsa.read_int(req[2]) + self.nonce_shift
        assert req[3].raw == b"\x01\x01\xff"          # certReq TRUE
        if self.status not in (0, 1):
            return der_seq(der_seq(der_int(self.status)))
        return der_seq(der_seq(der_int(self.status)), self.token(digest, nonce))


@pytest.fixture(scope="module", params=["rsa", "ec"])
def fake(request):
    return FakeTSA(request.param)


@pytest.fixture
def cert(tmp_path, photo):
    key = proof.load_or_create_key(tmp_path)
    return proof.make_cert(photo, key, "me.jpg", ["watermark"])


def _reset(f):
    f.status, f.nonce_shift, f.digest_override, f.include_cert = 0, 0, None, True


def test_request_der_roundtrip():
    d = tsa.sha256(b"hello")
    req = tsa.parse(tsa.build_request(d, 2 ** 62 + 5)).children()
    assert tsa.read_int(req[0]) == 1
    assert req[1].children()[1].body == d
    assert tsa.read_int(req[2]) == 2 ** 62 + 5
    assert tsa.read_oid(tsa.parse(der_oid("1.2.840.113549.1.9.16.1.4"))) == "1.2.840.113549.1.9.16.1.4"
    with pytest.raises(ValueError):
        tsa.build_request(b"short", 1)


def test_add_and_check_timestamp(fake, cert):
    _reset(fake)
    proof.add_timestamp(cert, "http://tsa.test", post=fake)
    ts = cert["timestamp"]
    assert ts["standard"] == "RFC 3161" and ts["tsa"] == "http://tsa.test"
    assert ts["digest"] == proof.stamp_digest(cert).hex()
    # 타임스탬프는 서명 뒤에 붙지만 전자서명은 그대로 유효해야 한다
    assert proof.check_signature(cert)
    chk = proof.check_timestamp(cert)
    assert chk.ok, chk.reason
    assert chk.info.time == GEN_TIME and "ProtectKit Test TSA" in chk.info.tsa_subject
    # JSON 으로 저장했다 다시 읽어도 유효
    again = json.loads(json.dumps(cert, ensure_ascii=False))
    assert proof.check_timestamp(again).ok


def test_tampered_cert_breaks_timestamp(fake, cert):
    _reset(fake)
    proof.add_timestamp(cert, "http://tsa.test", post=fake)
    bad = dict(cert, label="someone-else.jpg")
    assert not proof.check_signature(bad)
    chk = proof.check_timestamp(bad)
    assert not chk.ok and "해시 불일치" in chk.reason


def test_tampered_token_is_rejected(fake, cert):
    _reset(fake)
    proof.add_timestamp(cert, "http://tsa.test", post=fake)
    raw = base64.b64decode(cert["timestamp"]["token"])
    old = GEN_TIME.strftime("%Y%m%d%H%M%S").encode()
    forged = raw.replace(old, b"20200101000000")      # 시각을 앞당기려는 위조
    assert forged != raw
    chk = proof.check_timestamp(dict(cert, timestamp=dict(cert["timestamp"], token=base64.b64encode(forged).decode())))
    assert not chk.ok and "변조" in chk.reason
    chk = proof.check_timestamp(dict(cert, timestamp=dict(cert["timestamp"], token="!!!")))
    assert not chk.ok
    assert proof.check_timestamp({"timestamp": {"token": base64.b64encode(b"\x30\x03abc").decode()}}).ok is False


def test_bad_tsa_responses(fake, cert):
    d = proof.stamp_digest(cert)
    _reset(fake)
    fake.nonce_shift = 1
    with pytest.raises(tsa.TimestampError, match="nonce"):
        tsa.request_token(d, "http://tsa.test", post=fake)
    _reset(fake)
    fake.digest_override = tsa.sha256(b"other")
    with pytest.raises(tsa.TimestampError, match="해시 불일치"):
        tsa.request_token(d, "http://tsa.test", post=fake)
    _reset(fake)
    fake.status = 2
    with pytest.raises(tsa.TimestampError, match="거절"):
        tsa.request_token(d, "http://tsa.test", post=fake)
    _reset(fake)
    fake.include_cert = False
    with pytest.raises(tsa.TimestampError, match="인증서"):
        tsa.request_token(d, "http://tsa.test", post=fake)
    with pytest.raises(tsa.TimestampError, match="http"):
        tsa.request_token(d, "file:///etc/passwd", post=fake)
    with pytest.raises(tsa.TimestampError, match="해석"):
        tsa.request_token(d, "http://tsa.test", post=lambda u, b, t: b"<html>nope</html>")
    _reset(fake)


def test_network_failure_keeps_cert(cert):
    def offline(url, body, timeout):
        raise OSError("network unreachable")
    note = stamp_note(cert, "http://tsa.test", post=offline)
    assert "붙이지 못했어요" in note and "protectkit stamp" in note
    assert "timestamp" not in cert and proof.check_signature(cert)


def test_pipeline_and_verify_show_timestamp(tmp_path, photo, monkeypatch, fake):
    _reset(fake)
    monkeypatch.setattr(tsa, "_http_post", fake)
    key = proof.load_or_create_key(tmp_path)
    r = protect(Image.fromarray(photo), Options(label="mine.jpg", timestamp=True, tsa_url="http://tsa.test"), key)
    assert any("공개 타임스탬프를 붙였어요" in n for n in r.notes)
    assert proof.check_signature(r.proof) and proof.check_timestamp(r.proof).ok
    me = proof.owner_id_of(proof.pub_bytes(key)).hex()
    text = "\n".join(proof.verify(r.image, [r.proof], me))
    assert "공개 타임스탬프 유효" in text and "2026-12-31 05:18:00 UTC" in text and "결론" in text
    # 기본값은 꺼져 있어 외부로 아무것도 보내지 않는다
    calls = fake.calls
    r2 = protect(Image.fromarray(photo), Options(label="x.jpg"), key)
    assert fake.calls == calls and "timestamp" not in r2.proof
    assert "타임스탬프" not in "\n".join(proof.verify(r2.image, [r2.proof], me))


def test_cli_stamp(tmp_path, photo, monkeypatch, capsys, fake):
    _reset(fake)
    monkeypatch.setattr(tsa, "_http_post", fake)
    key = proof.load_or_create_key(tmp_path / "k")
    pf = tmp_path / "a.proof.json"
    pf.write_text(json.dumps(proof.make_cert(photo, key, "a.jpg"), ensure_ascii=False), "utf-8")
    bad = tmp_path / "b.proof.json"
    bad.write_text(json.dumps(dict(proof.make_cert(photo, key, "b.jpg"), label="x")), "utf-8")
    assert cli.main(["stamp", str(pf), "--tsa", "http://tsa.test"]) == 0
    cert = json.loads(pf.read_text("utf-8"))
    assert proof.check_signature(cert) and proof.check_timestamp(cert).ok
    before = fake.calls
    assert cli.main(["stamp", str(pf)]) == 0          # 이미 있으면 다시 받지 않음
    assert fake.calls == before and "이미 타임스탬프" in capsys.readouterr().out
    assert cli.main(["stamp", str(bad)]) == 1         # 서명이 깨진 증명서에는 붙이지 않음
    assert "timestamp" not in json.loads(bad.read_text("utf-8"))


OPENSSL_CNF = """
[ req ]
distinguished_name = dn
[ dn ]
[ tsa ]
default_tsa = tsa_config
[ tsa_config ]
dir = {d}
serial = $dir/serial
signer_cert = $dir/tsa.crt
signer_key = $dir/tsa.key
signer_digest = sha256
default_policy = 1.2.3.4.1
digests = sha256
accuracy = secs:1
ordering = no
tsa_name = no
ess_cert_id_chain = no
ess_cert_id_alg = sha256
[ tsa_ext ]
basicConstraints = critical,CA:false
extendedKeyUsage = critical,timeStamping
"""


@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl 명령이 없음")
def test_openssl_interop(tmp_path, cert):
    """실제 TSA 구현(openssl ts)이 만든 응답을 읽고, 우리 요청을 openssl 이 받아들이는지 확인."""
    d = tmp_path
    (d / "serial").write_text("01\n")
    cnf = d / "ts.cnf"
    cnf.write_text(OPENSSL_CNF.format(d=d))

    def run(*args):
        r = subprocess.run(["openssl", *args], capture_output=True, cwd=d)
        if r.returncode != 0:
            pytest.skip("openssl ts 를 쓸 수 없음: " + r.stderr.decode(errors="replace")[:200])
        return r.stdout

    run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "tsa.key", "-out", "tsa.crt", "-days", "30",
        "-subj", "/CN=OpenSSL Test TSA", "-config", str(cnf), "-extensions", "tsa_ext")

    def openssl_post(url, body, timeout):
        (d / "req.tsq").write_bytes(body)
        run("ts", "-reply", "-config", str(cnf), "-queryfile", "req.tsq", "-out", "resp.tsr")
        return (d / "resp.tsr").read_bytes()

    proof.add_timestamp(cert, "http://openssl.test", post=openssl_post)
    chk = proof.check_timestamp(cert)
    assert chk.ok, chk.reason
    assert "OpenSSL Test TSA" in chk.info.tsa_subject
    assert abs((chk.info.time - dt.datetime.now(dt.timezone.utc)).total_seconds()) < 120
    # README 안내대로 openssl 로도 같은 증명서 해시에 대해 검증되는지
    (d / "tok.tsr").write_bytes(base64.b64decode(cert["timestamp"]["token"]))
    out = subprocess.run(["openssl", "ts", "-verify", "-token_in", "-in", "tok.tsr", "-digest",
                          cert["timestamp"]["digest"], "-CAfile", "tsa.crt"], capture_output=True, cwd=d)
    assert b"Verification: OK" in out.stdout, out.stderr
