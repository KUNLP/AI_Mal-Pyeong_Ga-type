# 한국 문화 QA 데이터셋 처리 시스템

이 프로젝트는 **한국 문화 관련 QA 데이터셋**을 로드하고, 문제 유형별 맞춤 처리기를 통해 AI 모델로 처리한 뒤, 결과를 분석·저장하는 시스템입니다.

---

## 📂 프로젝트 구조

```
root/
├── main.py                       # 메인 실행 스크립트
├── model_handler.py              # 모델/토크나이저 로드 및 generate 함수 래퍼
├── utils.py                       # 데이터 로드 및 CLI 인자 파서
├── processors/                    # 문제 유형별 처리 모듈
│   ├── __init__.py
│   ├── short_answer_processor.py      # 단답형 문제 처리기
│   ├── multiple_choice_processor.py   # 객관식 문제 처리기
│   └── descriptive_processor.py       # 서술형 문제 처리기
├── data/                          # 데이터 디렉토리
│   ├── inputs/                    # 입력 데이터
│   └── outputs/                   # 출력 데이터
├── pyproject.toml                  # Python 버전 및 의존성 정의
├── uv.lock                         # uv 패키지 잠금 파일
└── README.md
```

---

## 🛠️ 설치 및 실행 방법

### 1. 가상환경 준비

이 프로젝트는 [uv](https://github.com/astral-sh/uv) 패키지 매니저 사용을 권장합니다.

**MacOS / Linux**

```bash
# uv 미설치 시 설치
curl -LsSf https://astral.sh/uv/install.sh | sh
```



### 2. 프로젝트 설치

프로젝트 루트 디렉토리에서:

```bash
uv sync
```


### 3. 실행

```bash
uv run main.py -i "입력 JSON 경로" -o "출력 JSON 경로" -d "디바이스 인덱스"
```

---

## ⚙️ CLI 옵션

| 옵션             | 설명            | 기본값                                              |
| -------------- | ------------- | ------------------------------------------------ |
| `-i, --input`  | 입력 JSON 파일 경로 | `./data/inputs/korean_culture_qa_V1.0_dev+.json` |
| `-o, --output` | 출력 JSON 파일 경로 | `./data/outputs/predicts.json`                   |
| `-d, --device` | 실행할 디바이스 인덱스  | `0`                                              |

### 도움말 보기:

```bash
uv run main.py --help
```
