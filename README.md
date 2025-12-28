# 한국 문화 QA 데이터셋 처리 시스템

이 프로젝트는 **한국 문화 관련 QA 데이터셋**을 로드하고, 문제 유형별 맞춤 처리기를 통해 AI 모델로 처리한 뒤, 결과를 분석·저장하는 시스템입니다.

---

## 📂 프로젝트 구조

```text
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

## 🧩 문제 설정 및 접근 방식 (KUNLP 모델 기술 요약)

본 시스템은 **한국문화 QA 데이터셋**의 문항을 *유형(선다형/단답형/서술형)* 별로 분기 처리하여, 각 유형에 최적화된 프롬프트·생성 전략으로 **정답 생성 및 결과 저장**까지 수행합니다. 데이터셋은 총 **598문항**(학습 491 / 검증 98)으로 구성되며, 선다형·단답형·서술형의 상이한 출력 제약을 반영한 처리 파이프라인이 핵심입니다.

### 문제 정의
- **선다형(ACC)**: 보기 번호를 선택하도록 유도하는 프롬프트/출력 제약 적용
- **단답형(EM)**: 5어절 이하의 짧은 정답을 안정적으로 내도록 출력 형식 통제
- **서술형(ROUGE/BERTScore/BLEURT 기반 평가)**: 300~500자 내외의 **논리적·문화적 맥락 설명**을 생성하도록 프롬프트를 구조화하고, 강화학습으로 품질을 끌어올리는 전략을 사용

### 방법론
1. **유형별 Processor 기반 분기 처리**
   - `processors/` 하위 모듈에서 문항 유형별 프롬프트 템플릿/후처리 정책을 분리하여 유지보수성과 재현성을 확보합니다.
2. **서술형 품질 향상을 위한 VERL 기반 GRPO 적용**
   - 서술형은 학습 데이터가 제한적인 환경에서 지도학습 과적합 위험이 커, **강화학습 기반 미세조정(GRPO)**를 적용하여 응답 품질(일관성/정확성/설명력)을 개선했습니다.
3. **데이터 전처리 최소화**
   - 제공된 데이터는 원칙적으로 그대로 활용(별도 전처리 미수행)하되, 실험 설정/프롬프트/학습 전략에서 성능을 확보하는 방향으로 설계했습니다.

---

## 🧠 서술형 강화학습(선택): VERL(Volcengine) + GRPO

서술형 성능 개선 실험은 **VERL(Volcano Engine Reinforcement Learning)** 프레임워크의 GRPO 구현을 기반으로 수행했습니다. 실험/재현 시에도 **VERL은 아래 공식 레포 코드를 사용**하세요:  
https://github.com/volcengine/verl

### 설치 (uv 기준)

```bash
# VERL 설치 (공식 레포 사용)
uv pip install git+https://github.com/volcengine/verl.git

# (필요 시) 의존성 설치 스크립트
bash scripts/install_vllm_sglang_mcore.sh

# (레포 클론 후) 로컬 패키지 설치 예시
uv pip install --no-deps -e .
```

---

## 📈 성능 요약 (서술형 중심)

서술형(Descriptive) 품질 개선을 위해 **프롬프트 최적화**와 **GRPO 강화학습**을 각각/조합하여 비교했으며, **GRPO + Prompt 조합이 최고 성능**을 기록했습니다.

| 설정 | ROUGE-1 | BERTScore | BLEURT | 서술형 평균 |
|---|---:|---:|---:|---:|
| Base | 44.87 | 72.95 | 55.63 | 57.82 |
| Base + Prompt | 47.54 | 73.44 | 55.54 | 58.84 |
| GRPO | 47.26 | 74.22 | 57.13 | 59.54 |
| **GRPO + Prompt** | **50.30** | **75.57** | **59.34** | **61.73** |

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
