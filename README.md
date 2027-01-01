<div align="center">

<img src="docs/banner.svg" alt="ProtectKit — 딥페이크·AI 사진 악용 방지 올인원 도구" width="100%">

[![CI](https://github.com/6gaek119-art/protectkit/actions/workflows/ci.yml/badge.svg)](https://github.com/6gaek119-art/protectkit/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/6gaek119-art/protectkit?color=4f8cff&label=release)](https://github.com/6gaek119-art/protectkit/releases/latest)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-3776AB?logo=python&logoColor=white)](#설치)
[![License: MIT](https://img.shields.io/badge/license-MIT-22c55e)](LICENSE)
[![Auto update](https://img.shields.io/badge/auto%20update-every%205%20days-8b5cf6)](ROADMAP.md)

**누군가 내 사진을 ChatGPT 같은 AI에 올려 딥페이크를 요청하는 상황에 대비해,<br>
SNS에 올리기 전에 여러 겹의 보호를 걸어 두는 무료 오픈소스 도구**

[**⬇️ 다운로드**](https://github.com/6gaek119-art/protectkit/releases/latest) ·
[**🚀 빠른 시작**](#설치) ·
[**⚖️ 법적 고지**](LEGAL.md) ·
[**🗺️ 로드맵**](ROADMAP.md) ·
[**📝 변경 내역**](CHANGELOG.md) ·
[**🆘 피해 지원 1366**](#피해를-입었다면)

</div>

<table>
<tr>
<td width="25%" align="center"><b>🔍 안전 점검</b><br><sub>위치·기종 정보 제거<br>해상도 축소, 얼굴 노출 경고</sub></td>
<td width="25%" align="center"><b>🧠 AI 방해</b><br><sub>CLIP·SigLIP·SD·FLUX<br>(+선택: 대형 CLIP ViT-L/14)<br>인코더 동시 교란</sub></td>
<td width="25%" align="center"><b>🙂 얼굴 보호</b><br><sub>얼굴 인식 모델이<br>다른 사람으로 인식</sub></td>
<td width="25%" align="center"><b>🔏 원본 증명</b><br><sub>크롭에도 버티는 워터마크<br>+ 전자서명 증명서</sub></td>
</tr>
</table>

> ⚠️ 본인 사진 또는 동의를 받은 사진에만 사용하세요.
> **완벽한 차단은 불가능합니다.** 이 도구는 악용을 *어렵게* 만들고, 악용되었을 때 *증명*할 수 있게 해 줍니다.
> 목적, 허용·금지되는 이용, 관련 법률, 책임의 한계, 개인정보 처리는 **[법적 고지 (LEGAL.md)](LEGAL.md)**를 꼭 읽어 주세요.

---

## ChatGPT 같은 AI의 딥페이크 요청을 어떻게 막나요?

### AI가 사진을 다루는 과정

ChatGPT, Gemini 같은 AI에 사진을 올리고 "이 사람을 ○○하게 바꿔 줘"라고 요청하면, AI 안에서는 대략 이런 일이 일어납니다.

1. **이미지 이해 인코더**가 사진을 읽어 "어떤 사람이, 어떤 모습으로 있는지"를 숫자(임베딩)로 바꿉니다.
2. **이미지 생성·편집 모델**이 그 숫자를 바탕으로 새 이미지를 만듭니다.
   이때도 사진을 압축된 형태로 바꾸는 인코더(VAE 등)를 거칩니다.

### ProtectKit이 하는 일

사람 눈에는 거의 보이지 않는 미세한 노이즈(적대적 섭동)를 넣어, **위의 인코더들이 사진을 엉뚱하게 읽도록** 만듭니다.

| 보호 | 겨냥하는 부품 | 기대 효과 |
|---|---|---|
| AI 편집·딥페이크 방해 | CLIP·SigLIP 이미지 이해 인코더 (선택: 대형 CLIP ViT-L/14) | AI가 사진 속 인물·내용을 다른 것으로 인식 |
| 〃 | Stable Diffusion·FLUX 인코더 | 편집 결과가 원본 인물과 동떨어진 뭉개진 이미지가 됨 |
| 얼굴 인식 방해 | 얼굴 인식 모델 2종 | 얼굴을 "다른 사람"으로 인식 → 얼굴 바꾸기·학습 방해 |

"보통"·"강하게" 강도에서는 하늘·흰 벽·밝은 피부처럼 **노이즈가 눈에 잘 띄는 밝고 평평한 영역의 노이즈를 최대 50%까지 줄입니다.**
그만큼 보호 효과는 조금 약해질 수 있으니, 보호 효과가 우선이면 `--uniform-noise`(웹 화면에서는 선택지)로 끄세요.

### 솔직한 한계 — 꼭 읽어 주세요

- **ChatGPT·Gemini 등 비공개 AI에는 효과를 보장할 수 없습니다.**
  내부 부품이 공개되지 않아 직접 겨냥할 수 없습니다. ProtectKit은 공개된 *비슷한 종류*의 인코더 여러 개를 동시에 속여서,
  비공개 AI에도 효과가 **전이**되기를 노립니다. 연구에 따르면 이런 전이는 일부 경우에 일어나지만 항상 일어나지는 않으며,
  AI 서비스가 업데이트되면 효과가 달라질 수 있습니다.
- 가장 확실하게 효과를 볼 수 있는 대상은 **오픈소스 모델 기반의 합성 앱·사이트**입니다. 실제 악용도 이쪽에서 많이 일어납니다.
- 이미 인터넷에 올라간 원본은 보호할 수 없습니다. 새로 올리는 사진부터 적용하세요.
- 다시 저장하거나 필터를 입히면 효과가 약해집니다. **보호된 PNG를 그대로 올리세요.**
- 그래서 ProtectKit은 막는 것(사전 방어)에 더해 **증명하는 것(사후 대응)**도 함께 제공합니다. 아래 원본 증명을 꼭 같이 쓰세요.

### 직접 효과 확인하기

결과 화면의 **"보호 전/후: AI가 읽은 모습"**에서 오픈소스 인코더 기준의 효과를 바로 볼 수 있습니다.

결과에는 **독립 검증 점수**도 함께 표시됩니다. 보호에 쓴 모델로 잰 교란도는 "문제를 보고 푼 점수"라 실제보다 높게 나오기 쉬워서,
보호에 **전혀 쓰지 않은** 별도 모델(CLIP ViT-B/32)로 한 번 더 잰 값입니다. 처음 보는 모델에 효과가 얼마나 전이되는지 보여 주므로
기존 점수보다 낮게 나오는 것이 정상이며, 비공개 AI에서의 효과를 가늠하는 **참고치일 뿐 보장은 아닙니다.**
비공개 AI에서의 효과는 보호한 *본인 사진*을 해당 서비스에 직접 올려 확인해 보세요.
결과는 서비스마다, 시기마다 다를 수 있습니다.

---

## 전체 기능

1. **업로드 전 안전 점검**: GPS 위치·기종·촬영 시간 등 메타데이터 제거, 해상도 축소, 얼굴 노출 경고
2. **얼굴 인식 방해** (FaceGuard 엔진)
3. **AI 편집·딥페이크 방해** (ProtectPix 엔진 확장판, 이미지 이해 인코더 추가)
4. **원본 증명**: 보이지 않는 2중 워터마크 + 전자서명(Ed25519) 증명서
   - 크기 변경·압축에 강한 레이어 + **자르기(크롭)에 강한 레이어**
   - 좌우 반전하거나 살짝(±5° 이내) 기울인 사본에서도 검출
   - (선택) **공개 타임스탬프(RFC 3161)**: 제3자 타임스탬프 서버가 "이 시각에 이 증명서가 있었다"고 서명해 줌
5. **확인**: 의심 이미지가 내 원본에서 나온 것인지 판별 → 신고·삭제 요청 증거로 활용

### 워터마크 테스트 결과 (자동 테스트로 매번 검증)

| 변형 | 검출 |
|---|---|
| JPEG 압축 (품질 75 / 50) | ✅ |
| 크기 50% 축소 + JPEG, 크기 30% 축소 | ✅ |
| 밝기 조절, 약한 블러 | ✅ |
| 가장자리 자르기, 가운데만 남기기(40% 자르기), 정사각형 자르기 | ✅ |
| 좌우 반전 (+ JPEG, 50% 축소, 자르기) | ✅ |
| ±5° 이내 회전 (+ JPEG, 50% 축소, 자르기, 좌우 반전) | ✅ |
| 5°가 넘는 회전, 90° 회전, 상하 반전 | ❌ 지원하지 않음 |
| 표식 없는 이미지 오검출 | 0건 |

위 결과는 960×1280px 합성 시험 이미지 기준입니다. 작은 사진(짧은 변 약 400px 이하)이나 거친 무늬가 가득한 사진은
반전·회전에 자르기·축소·압축이 겹치면 찾지 못할 수 있습니다. **워터마크가 안 나왔다고 해서 내 사진이 아니라는 뜻은 아닙니다.**

화질 저하: PSNR 약 44.5dB (눈으로 구분하기 어려운 수준)

---

## 설치

Python 3.10 ~ 3.12

```bash
git clone https://github.com/6gaek119-art/protectkit.git
cd protectkit
pip install ".[all]"          # 전체 기능 (AI 모델 포함, 수 GB)
pip install --no-deps facenet-pytorch==2.6.0   # 얼굴 보호용 (버전 충돌 방지를 위해 따로 설치)
# pip install ".[app]"        # 안전 점검 + 원본 증명만 (가벼움)
```

AI 보호를 처음 실행할 때 모델 가중치를 자동으로 내려받습니다 (약 2GB, 독립 검증용 모델 포함 시 약 2.6GB, `--large` 사용 시 약 1.7GB 추가).
GPU(NVIDIA, Apple M 시리즈)가 있으면 자동으로 사용하며, CPU만 있으면 사진 한 장에 수 분 걸릴 수 있습니다.

## 사용법

### 웹 화면

```bash
python app.py     # 브라우저에서 http://127.0.0.1:7860
```

| 탭 | 하는 일 |
|---|---|
| 보호하기 | 사진 한 장 보호 + "보호 전/후: AI가 읽은 모습" 비교 |
| 여러 장 한꺼번에 | 사진 여러 장(최대 50장, 공용 서버 10장)을 한 번에 보호하고 **zip 하나로 다운로드**.<br>zip 안: `보호된_사진/`(올릴 사진), `증명서_따로보관/`(올리지 말고 보관), `결과.txt` |
| 확인하기 | 의심 사진이 내 원본에서 나온 것인지 증명서와 대조 (PC 버전만) |

### 명령줄

```bash
protectkit protect 사진.jpg --all -o protected      # 전체 보호
protectkit protect 사진폴더/ -o protected            # 안전 점검 + 원본 증명만
protectkit verify 의심사진.jpg -p protected/         # 확인
```

| 옵션 | 설명 |
|---|---|
| `--face` | 얼굴 인식 방해 |
| `--edit` | AI 편집·딥페이크 방해 |
| `--all` | 둘 다 |
| `--targets sd,clip,siglip,flux,clip_l` | 편집 방해 대상 선택 (기본 sd,clip,siglip) |
| `--large` | 대형 이미지 이해 모델 CLIP ViT-L/14 추가 (약 1.7GB, 2~3배 느림, 전이 가능성 향상 목적·보장 아님) |
| `-s low/medium/high` | 보호 강도 |
| `--uniform-noise` | 밝고 평평한 영역의 노이즈 줄이기를 끔 (노이즈가 더 보이지만 보호 효과 우선) |
| `--no-sign` | 워터마크·증명서 생략 |
| `--no-verify` | 독립 검증 점수 생략 (검증용 모델 약 600MB 다운로드 절약) |
| `--timestamp` | 증명서에 공개 타임스탬프(RFC 3161) 첨부 (인터넷 필요, 서버에는 증명서 해시값만 전송) |
| `--tsa 주소` | 타임스탬프 서버 바꾸기 (기본 `http://timestamp.digicert.com`, 예: `https://freetsa.org/tsr`) |

```bash
protectkit stamp protected/                          # 이미 만든 증명서에 타임스탬프 붙이기
```

### 공개 타임스탬프 (선택)

증명서의 생성 시각(`created`)은 내 컴퓨터 시계로 적기 때문에, 다툼이 생기면 "나중에 만든 것 아니냐"는 의심을 받을 수 있습니다.
`--timestamp` 를 켜면 국제 표준(RFC 3161) 타임스탬프 서버가 **"이 시각에 이 증명서가 이미 있었다"**고 전자서명해 주고,
그 토큰이 증명서 안(`timestamp` 칸)에 함께 저장됩니다. 합성물이 퍼지기 *전에* 원본을 갖고 있었다는 제3자 증거가 됩니다.

- 서버에는 증명서의 **SHA-256 해시값만** 보냅니다. 사진·키·파일 이름은 보내지 않습니다. 기본값은 꺼져 있습니다.
- `protectkit verify` 와 웹 화면의 확인 결과에 타임스탬프 시각·발급 기관이 표시됩니다.
- ProtectKit 은 토큰의 해시·서명이 맞는지 확인하지만, **TSA 인증서가 믿을 수 있는 기관까지 이어지는지(신뢰 체인)는 확인하지 않습니다.**
  제출 전 직접 확인하려면 TSA 의 루트 인증서(예: DigiCert 루트)를 내려받아 다음처럼 확인하세요.

  ```bash
  python -c "import json,base64;c=json.load(open('a.proof.json'));open('a.tsr','wb').write(base64.b64decode(c['timestamp']['token']));print(c['timestamp']['digest'])"
  openssl ts -verify -token_in -in a.tsr -digest <위에서 출력된 값> -CAfile <TSA 루트 인증서.pem>
  ```
- 타임스탬프는 "그 시각 이전에 있었다"는 것만 증명합니다. 공인 인증이나 법적 효력을 보장하지 않습니다 ([법적 고지](LEGAL.md) 참고).

## 서명 키 관리 (중요)

- 처음 실행할 때 `~/.protectkit/private_key.pem` 이 만들어집니다. (ProtectMark 키가 있으면 이어서 사용)
- **절대 남에게 주거나 인터넷에 올리지 마세요.** 컴퓨터를 바꿀 때는 이 파일을 옮기세요.
- 공용 서버(Hugging Face Space)에서는 키를 여러 사람이 공유하게 되므로 워터마크·증명서 기능이 자동으로 꺼집니다.

## 배포와 자동 업데이트

- **GitHub Releases**: 새 버전마다 설치 파일이 자동으로 첨부됩니다.
- **Hugging Face Space**: 설치 없이 웹에서 쓸 수 있는 버전 (설정 시 릴리스마다 자동 갱신)
- **자동 개선**: [ROADMAP.md](ROADMAP.md)의 계획에 따라 주기적으로 개선 버전이 `auto/` 브랜치에 올라오고,
  모든 자동 테스트를 통과한 경우에만 배포됩니다. 실패하면 배포하지 않고 이슈로 알립니다.
  변경 내역은 [CHANGELOG.md](CHANGELOG.md)에 기록됩니다.

## 피해를 입었다면

혼자 해결하려 하지 마세요. 국번 없이 **1366**으로 전화하면 디지털성범죄피해자지원센터로 연결되어
상담과 삭제 지원을 받을 수 있습니다. 온라인: https://d4u.stop.or.kr
신고할 때 ProtectKit 확인 결과와 증명서를 함께 제출하면 도움이 됩니다.

## 라이선스

- ProtectKit 코드: MIT
- 사용하는 공개 모델: facenet-pytorch(MIT, 가중치는 VGGFace2·CASIA-WebFace 학습 → 비상업적 연구 조건),
  stabilityai/sd-vae-ft-mse(MIT), FLUX.1-schnell VAE(Apache-2.0), openai/clip-vit-base-patch16(MIT),
  google/siglip-base-patch16-224(Apache-2.0), openai/clip-vit-large-patch14(MIT, 선택 옵션),
  openai/clip-vit-base-patch32(MIT, 독립 검증용)
- 얼굴 인식 가중치의 데이터셋 조건 때문에 **유료 판매에는 사용할 수 없습니다.** 무료 배포는 가능합니다.

## 기여하기

버그 제보, 기능 제안, 코드 기여 모두 환영합니다. [기여 가이드](CONTRIBUTING.md)와 [행동 강령](CODE_OF_CONDUCT.md)을 먼저 읽어 주세요.
보안 취약점은 공개 이슈 대신 [보안 정책](SECURITY.md)에 따라 제보해 주세요.

## 참고한 연구

- Shan et al., *Fawkes*, USENIX Security 2020
- Salman et al., *PhotoGuard*, ICML 2023
- 멀티모달 AI 대상 전이 공격 연구 (CLIP 계열 앙상블 공격)
