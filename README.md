# Consumer GPU Fine-Tuning: D&D 3.5 Rules Expert

> 소비자용 GPU 한 장으로 Llama 3.2 3B Instruct를 QLoRA 파인튜닝하여 D&D 3.5 규칙 전문가 모델을 만드는 엔드투엔드 파이프라인 프로젝트입니다.

Last updated: 2026-12-20

**대상 독자:** Python/Linux 기초가 있지만 ML/LLM은 처음인 개발자
**학습 방식:** 체험 → 감각 → 코드 읽기 (먼저 실행하고, 결과를 보고, 그 다음 코드를 이해)

---

## 프로젝트 개요

HuggingFace의 `m0no1/dnd-mechanics-dataset`(D&D 3.5 SRD 기반 Alpaca 형식 QA 데이터셋)을 Llama 3 Chat Template으로 전처리하고, Unsloth + QLoRA로 파인튜닝한 뒤, 평가·벤치마크·GGUF 변환·Ollama 서빙까지 단계별로 실행하는 학습용 프로젝트입니다.

### 파이프라인 흐름

```
데이터 다운로드 → 전처리 → QLoRA SFT 학습 → 평가 → GGUF 변환 → Ollama 서빙
     01             02         03            04        05           06
```

확장 단계 및 도구:

```
DPO 학습(07) → 벤치마크(08) → 실험 비교(experiments/) → Docker 스택(docker-compose.yml)
```

### 주요 기능 / 용도

- `scripts/01_download_data.py`: HuggingFace에서 데이터셋 다운로드 및 통계 탐색
- `scripts/02_prepare_data.py`: Llama 3 Chat Template 변환, Train/Validation 분리, 길이 필터링
- `scripts/03_train_sft.py`: Unsloth 기반 4-bit QLoRA SFT 학습, MLflow 기록, GPU 사용량 모니터링
- `scripts/04_evaluate.py` + `scripts/eval_metrics.py`: 베이스 vs 파인튜닝 모델 자동 메트릭 및 고정 질문 비교 평가
- `scripts/05_convert_gguf.py`: LoRA 병합 후 GGUF(Q4_K_M, Q8_0) 변환 및 Ollama Modelfile 생성
- `scripts/06_serve_ollama.py`: Ollama 모델 등록 및 테스트 질문 5개 실행
- `scripts/07_train_dpo.py`: SFT 모델 기반 DPO 선호도 학습
- `scripts/08_benchmark.py`: 커스텀 D&D 다지선다 + MMLU/HellaSwag(lm-evaluation-harness) 벤치마크
- `experiments/`: LoRA rank, 양자화, 베이스 모델 비교 스크립트
- `docker-compose.yml` + `monitoring/`: Ollama, Open-WebUI, MLflow, Prometheus, Grafana 스택

### 문서화된 실행 결과 (2026-03-12 최종 보고서 기준)

`docs/reports/final-project-report.md`에 기록된 결과입니다.

| 단계 | 고정 질문 정확률 |
|------|-----------------|
| 베이스 모델 (Llama 3.2 3B Instruct) | ~0% |
| SFT 1에폭 (QLoRA) | 28% (7/25) |
| SFT 3에폭 (QLoRA) | 56% (14/25) |
| SFT 3에폭 + DPO | 68% (17/25) |

- 3에폭 SFT: 총 6,813 스텝, 최적 Eval Loss 0.1216, 최대 VRAM 5,475 / 20,470 MB (RTX A4500 20GB 기준)
- 자동 메트릭(Validation 50샘플): Token F1 0.031 → 0.733, 키워드 매칭률 0.593 → 0.970, D&D 용어 밀도 0.064 → 0.275
- Catastrophic Forgetting 검증: HellaSwag -0.45%p, MMLU Abstract Algebra -2.00%p, MMLU High School Math +1.85%p
- 알려진 한계: `monster`(0%)와 `combat_rules`(25%)는 데이터셋 커버리지 부족(monster 0.8%, character_class 0.2%)이 원인으로 분석됨. Ollama GGUF 서빙은 llama.cpp CUDA 빌드 환경 문제로 응답 품질 이슈가 남아 있음

---

## 빠른 시작

### 1. 환경 설정

```bash
git clone <repository-url>
cd spec-consumer-gpu-finetuning

# 가상환경(.venv) 생성 + requirements.txt 설치
make setup
```

### 2. 환경 변수 설정

`.env.example`을 복사해 `.env`를 만들고 값을 설정합니다. `.env`는 `.gitignore`에 포함되어 있습니다.

```bash
cp .env.example .env
# HF_TOKEN, MLFLOW_TRACKING_URI, OLLAMA_HOST, OPEN_WEBUI_PORT, GRAFANA_ADMIN_PASSWORD 등 설정
```

### 3. 파이프라인 실행

```bash
# 전체 실행 (download → prepare → train → evaluate → convert)
make all
```

단계별 실행:

```bash
make download    # 1. 데이터셋 다운로드
make prepare     # 2. 데이터 전처리 (Train/Validation, chat template)
make train       # 3. QLoRA SFT 학습
make evaluate    # 4. 베이스 vs 파인튜닝 비교 평가
make convert     # 5. GGUF 변환 (Q4_K_M, Q8_0)
make serve       # 6. Ollama 서빙 + 테스트 (Ollama 설치 필요)
```

확장 기능:

```bash
make train-dpo        # DPO 학습 (configs/train_dpo.yaml)
make benchmark        # MMLU/HellaSwag + 커스텀 D&D 벤치마크
make experiment-rank  # LoRA rank (8/16/32/64) 비교
make experiment-quant # 양자화 방식 비교
make experiment-model # 베이스 모델 비교 (Llama/Qwen/Gemma)
make stack-up         # Docker Compose 스택 시작
make stack-down       # Docker Compose 스택 종료
make help             # 전체 명령어 목록
```

### 4. 결과 확인

```bash
# 평가 결과 (스크립트 실행 시 outputs/에 생성, *.json은 gitignore 대상)
cat outputs/eval_side_by_side.txt
cat outputs/eval_comparison.json

# 저장소에 포함된 로그/보고서
cat logs/eval_comparison.json
cat logs/training_log.txt
cat docs/reports/final-project-report.md

# MLflow UI
mlflow ui --backend-store-uri file:./mlruns
# 브라우저에서 http://localhost:5000 접속
```

### 5. Docker Compose 스택

| 서비스 | 이미지 | 호스트 포트 |
|--------|--------|-------------|
| Ollama | `ollama/ollama:latest` | 11434 |
| Open-WebUI | `ghcr.io/open-webui/open-webui:main` | 3000 (`OPEN_WEBUI_PORT`) |
| MLflow | `ghcr.io/mlflow/mlflow:v2.17.0` | 5000 |
| Prometheus | `prom/prometheus:latest` | 9090 |
| Grafana | `grafana/grafana:latest` | 3001 |

---

## 저장소 구조

```
spec-consumer-gpu-finetuning/
├── Makefile                    # 실행 진입점 (make 명령어)
├── requirements.txt            # Python 패키지 목록
├── .env.example                # 환경 변수 템플릿
├── docker-compose.yml          # Ollama/Open-WebUI/MLflow/Prometheus/Grafana 스택
│
├── configs/                    # YAML 설정
│   ├── train_sft.yaml          #   SFT 학습 (Llama 3.2 3B, r=16, alpha=32, 3 epochs, 4-bit)
│   ├── train_dpo.yaml          #   DPO 학습 (beta=0.1, 1 epoch, 1,000 preference 쌍)
│   ├── eval.yaml               #   평가 샘플 수, 고정 질문, 키워드, 형식 패턴
│   └── serve.yaml              #   Ollama 모델명, GGUF 경로, 테스트 질문
│
├── scripts/                    # 핵심 파이프라인 스크립트
│   ├── 01_download_data.py     #   데이터셋 다운로드 + 탐색
│   ├── 02_prepare_data.py      #   전처리 + Chat Template 변환
│   ├── 03_train_sft.py         #   QLoRA SFT 학습
│   ├── 04_evaluate.py          #   베이스 vs 파인튜닝 비교 평가
│   ├── 05_convert_gguf.py      #   GGUF 변환 + Modelfile 생성
│   ├── 06_serve_ollama.py      #   Ollama 서빙 + 테스트
│   ├── 07_train_dpo.py         #   DPO 학습
│   ├── 08_benchmark.py         #   벤치마크
│   └── eval_metrics.py         #   평가 메트릭 유틸리티
│
├── experiments/                # 실험 비교 스크립트
│   ├── compare_rank.py
│   ├── compare_quant.py
│   └── compare_base_model.py
│
├── monitoring/                 # Prometheus + Grafana 설정/대시보드
├── models/                     # 모델 산출물 (대용량 가중치 *.gguf, *.safetensors는 gitignore)
│   ├── sft-dnd-lora/lora-adapter/   # LoRA 설정/토크나이저 (가중치 제외)
│   └── gguf/                        # Modelfile, 설정/토크나이저 (GGUF 가중치 제외)
├── data/                       # 데이터셋 캐시 메타데이터 (raw/, processed/)
├── logs/                       # 학습/평가/변환 로그 및 eval_comparison.json
├── outputs/                    # eval_side_by_side.txt (기타 결과물은 gitignore)
├── docs/                       # plans/, reports/ (최종 보고서, 분석, 작업 일지)
└── research/                   # 관련 주제 리서치 노트 (01~14)
```

---

## 요구사항 / 주의사항

### 시스템 요구사항

| 항목 | 최소 | 권장 |
|------|------|------|
| GPU | RTX 3060 12GB | RTX 4070 Ti 16GB+ |
| RAM | 16GB | 32GB |
| 디스크 | 30GB 여유 | 50GB+ |
| CUDA | 11.8+ | 12.1+ |
| Python | 3.10+ | 3.11 |
| OS | Ubuntu 20.04+ | Ubuntu 22.04 |

- QLoRA(`load_in_4bit: true`)를 사용하므로 8GB VRAM GPU에서도 실행 가능하다고 설정 파일에 안내되어 있습니다.
- `Makefile`의 `setup`은 `python3 -m venv .venv` 후 `.venv/bin/pip`로 설치하므로 Linux/macOS 경로 기준입니다.
- 실제 검증 환경은 NVIDIA RTX A4500 20GB, CUDA 12.8, Python 3.11.10, Ubuntu Linux입니다 (`docs/reports/final-project-report.md`).

### 주의사항

- 대용량 파일(`*.gguf`, `*.safetensors`, `*.bin`, LoRA 체크포인트, `models/dpo-dnd-lora/`, `mlruns/`, `outputs/*.json`, `*.log`)은 `.gitignore`로 제외되어 저장소에 포함되지 않습니다. 재현 시 각 단계를 직접 실행해야 합니다.
- `make serve`는 Ollama 설치와 실행 중인 서버(`OLLAMA_HOST`, 기본 `http://localhost:11434`)가 필요합니다.
- 최종 보고서 기준으로 GGUF 파일의 Ollama 서빙은 llama.cpp CUDA 빌드 없이 CPU 전용으로 실행되어 응답 품질 이슈가 남아 있으며, CUDA 플래그(`-DLLAMA_CUDA=ON`)로 재빌드가 해결 방향으로 기록되어 있습니다.
- VRAM 부족 시 `configs/train_sft.yaml`에서 `per_device_train_batch_size`, `gradient_accumulation_steps`, `max_seq_length`를 조정합니다.
- 사용된 모델(Llama 3.2)과 데이터셋의 라이선스는 각각 확인해야 합니다.

### 참고 문서

- `docs/reports/final-project-report.md` — 최종 결과 및 재현 가이드
- `docs/reports/overfitting-evaluation-report-2026-03-12.md` — 과적합 평가
- `docs/reports/epoch-comparison-analysis.md` — 1에폭 vs 3에폭 비교
- `docs/reports/dataset-quality-analysis.md` — 데이터셋 품질 분석
- `docs/reports/e2e-verification-report.md` — E2E 검증 보고서
- `docs/reports/work-journal.md` — 전체 작업 일지
- `research/` — QLoRA, unsloth, GGUF/Ollama, MLflow/DVC 등 리서치 노트
- `spec.md`, `plan.md`, `CLAUDE.md` — 프로젝트 스펙/계획 및 작업 규칙
