# 기여 가이드

ProtectKit에 관심을 가져 주셔서 감사합니다. 이 프로젝트는 **사람들이 자기 사진을 딥페이크 악용으로부터 지키도록 돕는 방어용 도구**입니다.
모든 기여는 이 목적에 맞아야 합니다.

## 기여할 수 있는 것

- 🐛 **버그 제보**: [이슈 양식](https://github.com/6gaek119-art/protectkit/issues/new/choose)의 "버그 제보"를 사용해 주세요.
- 💡 **기능 제안**: "기능 제안" 양식을 사용해 주세요. [ROADMAP.md](ROADMAP.md)에 이미 있는 항목인지 먼저 확인해 주세요.
- 🧪 **효과 검증**: 보호한 *본인 사진*으로 여러 AI 서비스에서 확인한 결과(성공·실패 모두)를 공유해 주시면 큰 도움이 됩니다.
  다른 사람의 사진이나 결과 이미지 자체는 올리지 말고, 서비스 이름·날짜·설정·결과 요약만 적어 주세요.
- 🌐 **번역, 문서 개선**, 🧑‍💻 **코드 기여**

## 받지 않는 기여

- 얼굴 생성·편집·교체 등 **합성물을 만드는 기능**
- 다른 사람의 사진을 수집·분석·추적하는 기능
- 한계나 법적 고지를 축소·삭제하는 변경

## 개발 환경

```bash
git clone https://github.com/6gaek119-art/protectkit.git
cd protectkit
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[test]"
python -m pytest -q          # 코어 테스트 (빠름)
# AI 모델 테스트 (수 GB 다운로드):
pip install -e ".[face,edit]" && pip install --no-deps facenet-pytorch==2.6.0
python -m pytest -q -m ai
```

## Pull Request 규칙

1. `main`에서 새 브랜치를 만들어 작업해 주세요.
2. 기능을 바꾸면 **테스트를 함께 추가**해 주세요. 모든 테스트가 통과해야 병합됩니다.
3. 사용자에게 보이는 문구는 한국어로 쓰고, 동작이 바뀌면 README와 [CHANGELOG.md](CHANGELOG.md)를 갱신해 주세요.
4. PR 양식의 체크리스트를 채워 주세요.

## 자동 개선 봇

이 저장소는 5일마다 자동 개선 작업이 `auto/vX.Y.Z` 브랜치를 올리고, 테스트를 통과하면 자동으로 배포됩니다.
`auto/` 로 시작하는 브랜치 이름은 사람이 쓰지 말아 주세요.

## 라이선스

기여한 코드는 저장소와 같은 [MIT 라이선스](LICENSE)로 배포되는 데 동의한 것으로 봅니다.
