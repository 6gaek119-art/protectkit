"""RFC 3161 공개 타임스탬프(TSA): "이 시각에 이 증명서가 이미 있었다"는 제3자 증거.

- TSA 서버에는 증명서의 SHA-256 해시(32바이트)만 보냅니다. 사진·키·이름은 보내지 않습니다.
- 받은 토큰은 다음을 확인합니다: 해시 일치, 요청 nonce 일치(받을 때), 서명된 속성의 메시지 다이제스트,
  토큰 안에 든 TSA 인증서로 한 서명.
- TSA 인증서가 믿을 수 있는 기관(루트)까지 이어지는지는 확인하지 않습니다.
  이 부분은 `openssl ts -verify` 로 따로 확인할 수 있습니다 (README 참고).

외부 패키지 없이 필요한 만큼의 DER(ASN.1)만 직접 읽고 씁니다.
"""
from __future__ import annotations

import hashlib
import secrets
import urllib.error
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable, List, Optional, Tuple

from cryptography import x509
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric import ec, padding, rsa

DEFAULT_TSA = "http://timestamp.digicert.com"
ALT_TSA = "https://freetsa.org/tsr"

# OID
SHA256 = "2.16.840.1.101.3.4.2.1"
_HASHES = {
    "1.3.14.3.2.26": hashes.SHA1,
    "2.16.840.1.101.3.4.2.1": hashes.SHA256,
    "2.16.840.1.101.3.4.2.2": hashes.SHA384,
    "2.16.840.1.101.3.4.2.3": hashes.SHA512,
}
_RSA_SIG = {
    "1.2.840.113549.1.1.1": None,  # rsaEncryption: 다이제스트 알고리즘을 따름
    "1.2.840.113549.1.1.5": hashes.SHA1,
    "1.2.840.113549.1.1.11": hashes.SHA256,
    "1.2.840.113549.1.1.12": hashes.SHA384,
    "1.2.840.113549.1.1.13": hashes.SHA512,
}
_EC_SIG = {
    "1.2.840.10045.4.3.2": hashes.SHA256,
    "1.2.840.10045.4.3.3": hashes.SHA384,
    "1.2.840.10045.4.3.4": hashes.SHA512,
}
OID_SIGNED_DATA = "1.2.840.113549.1.7.2"
OID_TST_INFO = "1.2.840.113549.1.9.16.1.4"
OID_MESSAGE_DIGEST = "1.2.840.113549.1.9.4"


class TimestampError(Exception):
    """타임스탬프를 받거나 해석하지 못함 (메시지는 사용자에게 그대로 보여 줄 수 있는 한국어)."""


# ---------------------------------------------------------------- DER 쓰기
def _len(n: int) -> bytes:
    if n < 0x80:
        return bytes([n])
    b = n.to_bytes((n.bit_length() + 7) // 8, "big")
    return bytes([0x80 | len(b)]) + b


def tlv(tag: int, content: bytes) -> bytes:
    return bytes([tag]) + _len(len(content)) + content


def der_int(v: int) -> bytes:
    b = v.to_bytes(max(1, (v.bit_length() + 8) // 8), "big", signed=True)
    return tlv(0x02, b)


def der_oid(oid: str) -> bytes:
    parts = [int(p) for p in oid.split(".")]
    out = bytearray([parts[0] * 40 + parts[1]])
    for p in parts[2:]:
        chunk = [p & 0x7F]
        p >>= 7
        while p:
            chunk.append(0x80 | (p & 0x7F))
            p >>= 7
        out += bytes(reversed(chunk))
    return tlv(0x06, bytes(out))


def der_seq(*items: bytes) -> bytes:
    return tlv(0x30, b"".join(items))


def der_set(*items: bytes) -> bytes:
    return tlv(0x31, b"".join(sorted(items)))


def der_octets(b: bytes) -> bytes:
    return tlv(0x04, b)


def der_null() -> bytes:
    return b"\x05\x00"


def message_imprint(digest: bytes) -> bytes:
    return der_seq(der_seq(der_oid(SHA256), der_null()), der_octets(digest))


def build_request(digest: bytes, nonce: int) -> bytes:
    """TimeStampReq (version 1, SHA-256, nonce, TSA 인증서 포함 요청)."""
    if len(digest) != 32:
        raise ValueError("SHA-256 해시(32바이트)가 필요합니다")
    return der_seq(der_int(1), message_imprint(digest), der_int(nonce), b"\x01\x01\xff")


# ---------------------------------------------------------------- DER 읽기
@dataclass
class Node:
    tag: int
    raw: bytes      # 태그·길이 포함 전체
    body: bytes     # 내용

    def children(self) -> List["Node"]:
        return list(_iter(self.body))


def _read(data: bytes, pos: int = 0) -> Tuple[Node, int]:
    try:
        tag = data[pos]
        if tag & 0x1F == 0x1F:
            raise TimestampError("지원하지 않는 형식의 타임스탬프예요")
        n = data[pos + 1]
        i = pos + 2
        if n & 0x80:
            k = n & 0x7F
            if k == 0 or k > 4:
                raise TimestampError("타임스탬프 형식이 올바르지 않아요")
            n = int.from_bytes(data[i:i + k], "big")
            i += k
        end = i + n
        if end > len(data):
            raise TimestampError("타임스탬프 데이터가 잘려 있어요")
        return Node(tag, data[pos:end], data[i:end]), end
    except IndexError:
        raise TimestampError("타임스탬프 데이터가 잘려 있어요") from None


def parse(data: bytes) -> Node:
    node, end = _read(data)
    if end != len(data):
        raise TimestampError("타임스탬프 형식이 올바르지 않아요 (남는 데이터)")
    return node


def _iter(body: bytes):
    pos = 0
    while pos < len(body):
        node, pos = _read(body, pos)
        yield node


def read_oid(node: Node) -> str:
    if node.tag != 0x06 or not node.body:
        raise TimestampError("타임스탬프 형식이 올바르지 않아요 (OID)")
    b = node.body
    parts = [b[0] // 40, b[0] % 40] if b[0] < 80 else [2, b[0] - 80]
    v = 0
    for c in b[1:]:
        v = (v << 7) | (c & 0x7F)
        if not c & 0x80:
            parts.append(v)
            v = 0
    return ".".join(map(str, parts))


def read_int(node: Node) -> int:
    if node.tag != 0x02:
        raise TimestampError("타임스탬프 형식이 올바르지 않아요 (정수)")
    return int.from_bytes(node.body, "big", signed=True)


def _gen_time(node: Node) -> datetime:
    if node.tag != 0x18:
        raise TimestampError("타임스탬프 형식이 올바르지 않아요 (시각)")
    s = node.body.decode("ascii")
    if not s.endswith("Z"):
        raise TimestampError("타임스탬프 시각에 UTC 표시가 없어요")
    s = s[:-1]
    main, _, frac = s.partition(".")
    t = datetime.strptime(main, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
    if frac:
        t = t.replace(microsecond=int((frac + "000000")[:6]))
    return t


# ---------------------------------------------------------------- 토큰 해석·검증
@dataclass
class TokenInfo:
    time: datetime
    hash_oid: str
    digest: bytes
    nonce: Optional[int]
    serial: int
    tsa_subject: str


@dataclass
class TokenCheck:
    ok: bool
    reason: str = ""
    info: Optional[TokenInfo] = None


def _signed_data(token: bytes) -> List[Node]:
    ci = parse(token).children()
    if len(ci) < 2 or read_oid(ci[0]) != OID_SIGNED_DATA or ci[1].tag != 0xA0:
        raise TimestampError("RFC 3161 타임스탬프 토큰이 아니에요")
    sd = ci[1].children()[0]
    if sd.tag != 0x30:
        raise TimestampError("RFC 3161 타임스탬프 토큰이 아니에요")
    return sd.children()


def _parts(token: bytes):
    sd = _signed_data(token)
    encap = sd[2].children()
    if read_oid(encap[0]) != OID_TST_INFO or len(encap) < 2:
        raise TimestampError("RFC 3161 타임스탬프 토큰이 아니에요 (TSTInfo 없음)")
    tst_der = encap[1].children()[0]
    if tst_der.tag != 0x04:
        raise TimestampError("타임스탬프 형식이 올바르지 않아요 (TSTInfo)")
    certs, signer_infos = [], None
    for n in sd[3:]:
        if n.tag == 0xA0:
            for c in n.children():
                if c.tag == 0x30:
                    try:
                        certs.append(x509.load_der_x509_certificate(c.raw))
                    except ValueError:
                        pass
        elif n.tag == 0x31:
            signer_infos = n.children()
    if not signer_infos:
        raise TimestampError("타임스탬프에 서명 정보가 없어요")
    return tst_der.body, certs, signer_infos[0]


def _tst_info(tst: bytes) -> Tuple[str, bytes, int, datetime, Optional[int]]:
    f = parse(tst).children()
    mi = f[2].children()
    hash_oid = read_oid(mi[0].children()[0])
    digest = mi[1].body
    serial = read_int(f[3])
    gen = _gen_time(f[4])
    nonce = None
    for n in f[5:]:
        if n.tag == 0x02:          # accuracy 는 SEQUENCE, ordering 은 BOOLEAN 이라 정수는 nonce 뿐
            nonce = read_int(n)
    return hash_oid, digest, serial, gen, nonce


def _find_cert(sid: Node, certs: List[x509.Certificate]) -> Optional[x509.Certificate]:
    if sid.tag == 0x30:                       # IssuerAndSerialNumber
        issuer, serial = sid.children()[:2]
        same = [c for c in certs if c.serial_number == read_int(serial)]
        for c in same:
            if c.issuer.public_bytes() == issuer.raw:
                return c
        if len(same) == 1:                    # 발급자 이름의 문자열 형식만 다르게 다시 쓰인 경우
            return same[0]
    elif sid.tag == 0x80:                     # [0] SubjectKeyIdentifier
        for c in certs:
            try:
                ski = c.extensions.get_extension_for_class(x509.SubjectKeyIdentifier).value.digest
            except x509.ExtensionNotFound:
                continue
            if ski == sid.body:
                return c
    return None


def _verify_signer(tst: bytes, certs: List[x509.Certificate], si: Node) -> x509.Certificate:
    f = si.children()
    sid, dig_alg = f[1], f[2]
    hash_cls = _HASHES.get(read_oid(dig_alg.children()[0]))
    if hash_cls is None:
        raise TimestampError("지원하지 않는 해시 방식의 타임스탬프예요")
    attrs = next((n for n in f[3:] if n.tag == 0xA0), None)
    if attrs is None:
        raise TimestampError("타임스탬프에 서명된 속성이 없어요")
    rest = [n for n in f[3:] if n.tag != 0xA0 and n.tag != 0xA1]
    sig_alg, sig = rest[0], rest[1]

    md = None
    for a in attrs.children():
        kids = a.children()
        if read_oid(kids[0]) == OID_MESSAGE_DIGEST:
            md = kids[1].children()[0].body
    h = hashes.Hash(hash_cls())
    h.update(tst)
    if md is None or md != h.finalize():
        raise TimestampError("타임스탬프 내용이 서명과 맞지 않아요 (변조 의심)")

    cert = _find_cert(sid, certs)
    if cert is None:
        raise TimestampError("타임스탬프에 TSA 인증서가 들어 있지 않아 서명을 확인할 수 없어요")
    signed = b"\x31" + attrs.raw[1:]          # [0] IMPLICIT → SET OF 로 바꿔서 서명 확인
    alg = read_oid(sig_alg.children()[0])
    pub = cert.public_key()
    try:
        if isinstance(pub, rsa.RSAPublicKey) and alg in _RSA_SIG:
            pub.verify(sig.body, signed, padding.PKCS1v15(), (_RSA_SIG[alg] or hash_cls)())
        elif isinstance(pub, ec.EllipticCurvePublicKey) and alg in _EC_SIG:
            pub.verify(sig.body, signed, ec.ECDSA(_EC_SIG[alg]()))
        else:
            raise TimestampError("지원하지 않는 서명 방식의 타임스탬프예요")
    except InvalidSignature:
        raise TimestampError("TSA 서명이 맞지 않아요 (변조 의심)") from None
    return cert


def check_token(token: bytes, digest: bytes, nonce: Optional[int] = None) -> TokenCheck:
    """토큰이 이 해시에 대해 TSA 가 서명한 것인지 확인한다. 예외 대신 결과를 돌려준다."""
    try:
        tst, certs, si = _parts(token)
        hash_oid, got, serial, gen, got_nonce = _tst_info(tst)
        cert = _verify_signer(tst, certs, si)
        info = TokenInfo(gen, hash_oid, got, got_nonce, serial, cert.subject.rfc4514_string())
        if hash_oid != SHA256 or got != digest:
            return TokenCheck(False, "타임스탬프가 이 증명서의 것이 아니에요 (해시 불일치)", info)
        if nonce is not None and got_nonce != nonce:
            return TokenCheck(False, "TSA 응답의 nonce 가 요청과 달라요", info)
        return TokenCheck(True, "", info)
    except TimestampError as e:
        return TokenCheck(False, str(e))
    except (IndexError, ValueError, UnicodeDecodeError):
        return TokenCheck(False, "타임스탬프 형식이 올바르지 않아요")


def token_from_response(resp: bytes) -> bytes:
    """TimeStampResp 에서 토큰을 꺼낸다. 거절 응답이면 TimestampError."""
    try:
        f = parse(resp).children()
        status = read_int(f[0].children()[0])
    except (IndexError, TimestampError):
        raise TimestampError("TSA 서버 응답을 해석하지 못했어요") from None
    if status not in (0, 1) or len(f) < 2:
        raise TimestampError(f"TSA 서버가 요청을 거절했어요 (상태 {status})")
    return f[1].raw


Post = Callable[[str, bytes, float], bytes]


def _http_post(url: str, body: bytes, timeout: float) -> bytes:
    req = urllib.request.Request(url, data=body, method="POST",
                                 headers={"Content-Type": "application/timestamp-query",
                                          "Accept": "application/timestamp-reply",
                                          "User-Agent": "ProtectKit"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read(1 << 20)


def request_token(digest: bytes, url: str = DEFAULT_TSA, timeout: float = 15.0,
                  post: Optional[Post] = None) -> Tuple[bytes, TokenInfo]:
    """TSA 에 해시만 보내 토큰을 받고, 바로 검증한 뒤 (토큰, 정보) 를 돌려준다."""
    if not url.lower().startswith(("http://", "https://")):
        raise TimestampError("TSA 주소는 http:// 또는 https:// 로 시작해야 해요")
    nonce = secrets.randbits(63)
    try:
        resp = (post or _http_post)(url, build_request(digest, nonce), timeout)
    except (urllib.error.URLError, OSError) as e:
        raise TimestampError(f"TSA 서버({url})에 연결하지 못했어요: {getattr(e, 'reason', e)}") from None
    token = token_from_response(resp)
    chk = check_token(token, digest, nonce)
    if not chk.ok:
        raise TimestampError(chk.reason)
    return token, chk.info


def sha256(data: bytes) -> bytes:
    return hashlib.sha256(data).digest()
