# Consumer GPU Fine-Tuning: D&D 3.5 Rules Expert

> 소비자용 GPU 한 장으로 오픈소스 LLM을 파인튜닝하여 D&D 3.5 규칙 전문가 모델을 만드는 엔드투엔드 프로젝트

**대상 독자:** Python/Linux 기초가 있지만 ML/LLM은 처음인 개발자
**학습 방식:** 체험 → 감각 → 코드 읽기 (먼저 실행하고, 결과를 보고, 그 다음 코드를 이해)

---

## 프로젝트 개요

이 프로젝트는 **QLoRA 기법**으로 Llama 3.2 3B 모델을 D&D 3.5 규칙 데이터셋(40,365개 QA)으로 파인튜닝하고,
변환/서빙/평가까지 전체 파이프라인을 체험하는 학습용 프로젝트입니다.

### 파이프라인 흐름

```
데이터 다운로드 → 전처리 → QLoRA 학습 → 평가 → GGUF 변환 → Ollama 서빙
     01             02         03         04        05           06
```

### 확장 기능

```
DPO 학습(07) → 벤치마크(08) → 실험 비교(experiments/) → Docker 스택(docker-compose)
```

---

## 현재 프로젝트 상태 (2026-03-05 기준)

### 파이프라인 진행 현황

```
✅ 01_download_data.py   → 완료 (40,365개 QA 다운로드)
✅ 02_prepare_data.py    → 완료 (Train 36,328 / Val 4,037)
⚠️ 03_train_sft.py      → 1 epoch 완료 (설정값 3 epoch 중 E2E 검증용 1 epoch만 실행)
✅ 04_evaluate.py        → 완료 (1-epoch 모델 기준 베이스 vs 파인튜닝 비교)
✅ 05_convert_gguf.py    → 완료 (Q4_K_M 1.9GB, Q8_0 3.2GB)
⏳ 06_serve_ollama.py    → 미실행 (Ollama 미설치 환경)
⏳ 07_train_dpo.py       → 미실행 (확장 기능)
⏳ 08_benchmark.py       → 미실행 (MMLU/HellaSwag 벤치마크)
```

### 1-epoch 학습 결과 요약

| 메트릭 | 값 |
|--------|-----|
| 총 스텝 | 2,271 |
| Loss 감소 | 3.978 → 0.133 (96.7% 감소) |
| 최종 Eval Loss | 0.125 |
| 키워드 매칭률 | 66% → 98% (+48.5%) |
| D&D 용어 밀도 | 0.067 → 0.274 (+309%) |
| GPU VRAM 사용 | 4,627 / 20,470 MB (22.6%) |

### 현재 산출물

```
models/sft-dnd-lora/lora-adapter/    # LoRA 어댑터 (1-epoch)
models/sft-dnd-lora/checkpoint-*/    # 학습 체크포인트 (1500, 2000, 2271)
models/gguf/*.gguf                   # GGUF 변환 모델 (Q4_K_M, Q8_0)
outputs/eval_comparison.json         # 평가 메트릭
outputs/eval_side_by_side.txt        # 베이스 vs 파인튜닝 답변 비교
logs/                                # 학습/평가/변환 전체 로그
```

### 남은 작업

1. **3 epoch 전체 학습** — `configs/train_sft.yaml`의 `num_train_epochs: 3`으로 이미 복원됨, 재실행 필요
2. **체계적 벤치마크** — `make benchmark`로 MMLU/HellaSwag 벤치마크 실행
3. **Ollama 서빙** — Ollama 설치 후 `make serve` 실행
4. **DPO 학습** (선택) — `make train-dpo`로 선호도 최적화 학습
5. **실험 비교** (선택) — `make experiment-rank/quant/model`로 하이퍼파라미터 비교

---

## 빠른 시작

### 1. 환경 설정

```bash
# 프로젝트 클론
git clone <repository-url>
cd consumer-gpu-finetuning

# 가상환경 생성 + 패키지 설치 (한 번만)
make setup
```

### 2. 환경 변수 설정

```bash
cp .env.example .env
# .env 파일을 열어 HuggingFace 토큰 등을 설정하세요
```

### 3. 전체 파이프라인 실행

```bash
# 전체 자동 실행 (다운로드 → 전처리 → 학습 → 평가 → 변환 → 서빙)
make all
```

또는 단계별로:

```bash
make download    # 1. 데이터셋 다운로드
make prepare     # 2. 데이터 전처리
make train       # 3. QLoRA SFT 학습
make evaluate    # 4. 베이스 vs 파인튜닝 비교 평가
make convert     # 5. GGUF 변환
make serve       # 6. Ollama 서빙 + 테스트
```

### 4. 현재 상태에서 이어서 하기

이미 1-epoch 학습 및 평가가 완료된 상태입니다. 이어서 작업하려면:

```bash
# 방법 A: 3 epoch 전체 학습부터 다시 (권장)
# configs/train_sft.yaml에서 num_train_epochs: 3 확인 후
make train       # ~4시간 소요 (RTX A4500 기준)
make evaluate    # 3-epoch 모델 평가
make convert     # GGUF 재변환
make serve       # Ollama 서빙

# 방법 B: 현재 1-epoch 모델로 벤치마크만 실행
make benchmark   # MMLU/HellaSwag + 커스텀 D&D 벤치마크

# 방법 C: 현재 GGUF 모델로 바로 서빙 (Ollama 설치 필요)
ollama create dnd-expert -f models/gguf/Modelfile
ollama run dnd-expert
```

### 5. 기존 결과 확인

```bash
# 학습 로그 확인
cat logs/training_log.txt

# 평가 결과 확인 (베이스 vs 파인튜닝 비교)
cat outputs/eval_side_by_side.txt

# MLflow UI로 학습 메트릭 시각화
mlflow ui --backend-store-uri file:./mlruns
# 브라우저에서 http://localhost:5000 접속
```

---

## 시스템 요구사항

| 항목 | 최소 | 권장 |
|------|------|------|
| GPU | RTX 3060 12GB | RTX 4070 Ti 16GB+ |
| RAM | 16GB | 32GB |
| 디스크 | 30GB 여유 | 50GB+ |
| CUDA | 11.8+ | 12.1+ |
| Python | 3.10+ | 3.11 |
| OS | Ubuntu 20.04+ | Ubuntu 22.04 |

> QLoRA(4-bit)를 사용하므로 **8GB VRAM GPU에서도 실행 가능**합니다.

---

## 프로젝트 구조

```
consumer-gpu-finetuning/
├── Makefile                    # 실행 진입점 (make 명령어)
├── requirements.txt            # Python 패키지 목록
├── .env.example                # 환경 변수 템플릿
│
├── configs/                    # 설정 파일 (YAML)
│   ├── train_sft.yaml          #   SFT 학습 하이퍼파라미터
│   ├── train_dpo.yaml          #   DPO 학습 설정
│   ├── eval.yaml               #   평가 설정
│   └── serve.yaml              #   서빙 설정
│
├── scripts/                    # 핵심 파이프라인 스크립트
│   ├── 01_download_data.py     #   데이터셋 다운로드 + 탐색
│   ├── 02_prepare_data.py      #   전처리 + Chat Template 변환
│   ├── 03_train_sft.py         #   QLoRA SFT 학습
│   ├── 04_evaluate.py          #   베이스 vs 파인튜닝 비교 평가
│   ├── 05_convert_gguf.py      #   GGUF 포맷 변환
│   ├── 06_serve_ollama.py      #   Ollama 서빙 + 테스트
│   ├── 07_train_dpo.py         #   DPO 학습 (확장)
│   └── 08_benchmark.py         #   자동 벤치마크 (확장)
│
├── experiments/                # 실험 비교 스크립트
│   ├── compare_rank.py         #   LoRA rank 비교 (8/16/32/64)
│   ├── compare_quant.py        #   양자화 레벨 비교
│   └── compare_base_model.py   #   베이스 모델 비교
│
├── docker-compose.yml          # Docker 서빙/모니터링 스택
├── monitoring/                 # Prometheus + Grafana 설정
│
├── data/                       # (자동 생성) 데이터셋
│   ├── raw/                    #   원본 데이터
│   └── processed/              #   전처리된 데이터
│
├── models/                     # (자동 생성) 모델 파일
│   ├── sft-dnd-lora/           #   LoRA 어댑터
│   ├── dpo-dnd-lora/           #   DPO 어댑터
│   └── gguf/                   #   GGUF 변환 파일
│
└── outputs/                    # (자동 생성) 평가 결과
```

---

## 각 단계 상세 설명

### Step 1: 데이터 다운로드 (`make download`)

HuggingFace에서 `m0no1/dnd-mechanics-dataset`을 다운로드합니다.
D&D 3.5 규칙에 대한 40,365개의 질문-답변 쌍(Alpaca 형식)입니다.

- 데이터 구조, 통계 정보 출력
- instruction 길이 분포 히스토그램 저장
- 저장 위치: `data/raw/dnd-mechanics/`

### Step 2: 데이터 전처리 (`make prepare`)

Alpaca 형식을 Llama 3 Chat Template으로 변환합니다.

- `instruction + input` → user 메시지, `output` → assistant 메시지
- Train(90%)/Validation(10%) 분할
- max_seq_length 초과 데이터 필터링
- 저장 위치: `data/processed/dnd-mechanics-chat/`

### Step 3: QLoRA SFT 학습 (`make train`)

**핵심 단계!** 4-bit 양자화 + LoRA로 적은 VRAM으로 파인튜닝합니다.

- Unsloth로 최적화된 모델 로딩 (2x 빠른 학습)
- SFTTrainer로 학습 진행
- MLflow에 학습 메트릭 자동 기록
- GPU VRAM/전력 사용량 모니터링
- 학습 전후 추론 비교 (D&D 질문 3개)

**실험 포인트:** `configs/train_sft.yaml`에서 값을 바꿔보세요!
- `lora_r`: 8 → 16 → 32 → 64 (어댑터 크기)
- `learning_rate`: 1e-4 → 2e-4 → 5e-4
- `num_train_epochs`: 1 → 3 → 5

### Step 4: 모델 평가 (`make evaluate`)

베이스 모델과 파인튜닝 모델을 나란히 비교합니다.

- Validation 데이터에서 50개 샘플 자동 평가
- 키워드 매칭률, 응답 완성도, D&D 용어 밀도 측정
- 고정 테스트 질문 10개로 답변 품질 비교
- 결과: `outputs/eval_comparison.json`, `outputs/eval_side_by_side.txt`

### Step 5: GGUF 변환 (`make convert`)

파인튜닝된 모델을 GGUF 포맷으로 변환합니다.

- LoRA 어댑터를 베이스 모델에 병합 (merge_and_unload)
- Q4_K_M, Q8_0 두 가지 양자화로 변환
- Ollama용 Modelfile 자동 생성
- 저장 위치: `models/gguf/`

### Step 6: Ollama 서빙 (`make serve`)

변환된 모델을 Ollama로 로컬 서빙합니다.

- Ollama 설치 확인 및 모델 등록
- 테스트 질문 5개 자동 실행
- 응답 시간, tokens/sec 측정
- 이후 `ollama run dnd-expert`로 직접 대화 가능!

---

## 확장 기능

### DPO 학습 (`make train-dpo`)

SFT 모델을 DPO(Direct Preference Optimization)로 추가 학습합니다.

- SFT 모델에서 선호도 데이터 자동 생성
- 원본 정답을 chosen, 생성된 답변을 rejected로 사용
- SFT vs SFT+DPO 비교

### 벤치마크 (`make benchmark`)

자동화된 벤치마크로 모델 성능을 정량 평가합니다.

- 커스텀 D&D 다지선다 벤치마크
- MMLU/HellaSwag로 Catastrophic Forgetting 측정
- lm-evaluation-harness 활용

### 실험 비교

```bash
make experiment-rank     # LoRA rank (8/16/32/64) 비교
make experiment-quant    # 양자화 레벨 비교
make experiment-model    # 베이스 모델 비교 (Llama/Qwen/Gemma)
```

### Docker Compose 스택

```bash
make stack-up    # 전체 스택 시작
make stack-down  # 스택 중지
```

포함 서비스:
- **Ollama** — 모델 서빙 (GPU)
- **Open-WebUI** — 웹 채팅 UI (http://localhost:3000)
- **MLflow** — 실험 추적 (http://localhost:5000)
- **Prometheus** — 메트릭 수집 (http://localhost:9090)
- **Grafana** — 모니터링 대시보드 (http://localhost:3001)

---

## 설정 파일 가이드

모든 설정은 `configs/` 디렉토리의 YAML 파일에서 관리합니다.
**스크립트를 수정하지 않고도** 설정 파일만 바꿔서 다양한 실험이 가능합니다.

| 파일 | 주요 설정 |
|------|-----------|
| `train_sft.yaml` | 모델, LoRA rank/alpha, 학습률, 에포크 수, 배치 크기 |
| `train_dpo.yaml` | DPO beta, 학습률, 선호도 샘플 수 |
| `eval.yaml` | 평가 샘플 수, 테스트 질문, D&D 키워드 |
| `serve.yaml` | Ollama 모델명, GGUF 경로, 테스트 질문 |

---

## 핵심 기술 스택

| 카테고리 | 기술 | 역할 |
|----------|------|------|
| 파인튜닝 | Unsloth + TRL | 2x 빠른 QLoRA 학습 |
| 양자화 | bitsandbytes | 4-bit 양자화 (VRAM 절약) |
| 어댑터 | PEFT (LoRA) | 적은 파라미터만 학습 |
| 데이터 | HuggingFace Datasets | 데이터셋 관리 |
| 변환 | llama.cpp (GGUF) | 추론 최적화 포맷 |
| 서빙 | Ollama | 로컬 모델 서빙 |
| 실험 추적 | MLflow | 학습 메트릭 기록/비교 |
| 벤치마크 | lm-evaluation-harness | 자동 성능 평가 |
| 모니터링 | Prometheus + Grafana | 시스템 메트릭 시각화 |

---

## 데이터셋 정보

**D&D 3.5 Mechanics Dataset** (`m0no1/dnd-mechanics-dataset`)

- **크기:** 40,365개 QA 쌍
- **형식:** Alpaca (instruction, input, output)
- **주제:** D&D 3.5 SRD 기반 규칙, 주문, 전투, 캐릭터 빌드
- **선정 이유:** 일반 LLM이 잘 모르는 니치(niche) 도메인이라 파인튜닝 효과가 뚜렷하게 나타남

---

## 트러블슈팅

### VRAM 부족 (CUDA Out of Memory)

`configs/train_sft.yaml`에서:
```yaml
per_device_train_batch_size: 2   # 4 → 2로 줄이기
gradient_accumulation_steps: 8   # 4 → 8로 늘리기 (유효 배치 크기 유지)
max_seq_length: 1024             # 2048 → 1024로 줄이기
```

### Ollama 모델 등록 실패

```bash
# Ollama가 실행 중인지 확인
ollama list

# Ollama 서비스 시작
ollama serve &

# 수동으로 모델 등록
ollama create dnd-expert -f models/gguf/Modelfile-q4_k_m
```

### MLflow UI 확인

```bash
mlflow ui --backend-store-uri file:./mlruns
# 브라우저에서 http://localhost:5000 접속
```

---

## Make 명령어 전체 목록

```bash
make help            # 사용 가능한 명령어 목록
make setup           # 가상환경 + 패키지 설치
make download        # 데이터셋 다운로드
make prepare         # 데이터 전처리
make train           # QLoRA SFT 학습
make evaluate        # 모델 평가
make convert         # GGUF 변환
make serve           # Ollama 서빙
make train-dpo       # DPO 학습 (확장)
make benchmark       # 벤치마크 (확장)
make experiment-rank # LoRA rank 비교 실험
make experiment-quant # 양자화 비교 실험
make experiment-model # 베이스 모델 비교 실험
make stack-up        # Docker 스택 시작
make stack-down      # Docker 스택 중지
make all             # 전체 파이프라인 (download→serve)
make clean           # 임시 파일 정리
```

---

## 라이선스

이 프로젝트는 학습 목적으로 제작되었습니다.
사용된 모델과 데이터셋의 라이선스를 각각 확인해주세요.

- **Llama 3.2:** [Meta Llama License](https://llama.meta.com/llama3/license/)
- **D&D 3.5 SRD:** Open Game License (OGL)
- **데이터셋:** HuggingFace에서 제공하는 라이선스 참고
