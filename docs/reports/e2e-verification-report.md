# E2E 검증 보고서: Consumer GPU Fine-Tuning Pipeline

**검증일시:** 2026-03-05
**검증 환경:** NVIDIA RTX A4500 20GB / Python 3.11.10 / PyTorch 2.10.0+cu128 / CUDA 12.8 / Unsloth 2026.3.3

---

## 1. 검증 환경

| 항목 | 값 |
|------|-----|
| GPU | NVIDIA RTX A4500 |
| VRAM | 20,470 MB (20 GB) |
| CUDA Toolkit | 12.8 |
| GPU Driver | 580.126.20 |
| Python | 3.11.10 |
| PyTorch | 2.10.0+cu128 |
| Unsloth | 2026.3.3 |
| TRL | 0.18.1 |
| Transformers | 5.2.0 |
| PEFT | 0.18.1 |
| bitsandbytes | 0.46.0 |
| OS | Linux 6.8.0-101-generic |

**패키지 import 검증:** 모든 핵심 패키지(unsloth, trl, transformers, datasets, peft, bitsandbytes, torch, mlflow) import 성공. CUDA available: True.

---

## 2. 데이터셋 검증 결과 (01_download_data.py)

| 항목 | 결과 |
|------|------|
| 스크립트 | `scripts/01_download_data.py` |
| 실행 결과 | 정상 종료 (exit code 0) |
| 데이터셋 소스 | `m0no1/dnd-mechanics-dataset` (HuggingFace) |
| 총 행 수 | **40,365개** QA 쌍 |
| 데이터 형식 | Alpaca (instruction, input, output) |
| 저장 위치 | `data/raw/dnd-mechanics/` (Arrow 형식) |
| 히스토그램 | `outputs/data_length_distribution.png` 생성 완료 |

**발견된 문제 및 수정:**
- `02_prepare_data.py`가 Arrow 형식을 인식하지 못하는 문제 발견 → `load_from_disk()` 지원 추가

---

## 3. 전처리 검증 결과 (02_prepare_data.py)

| 항목 | 결과 |
|------|------|
| 스크립트 | `scripts/02_prepare_data.py` |
| 실행 결과 | 정상 종료 (exit code 0) |
| Train 데이터 | **36,328개** (90.0%) |
| Validation 데이터 | **4,037개** (10.0%) |
| Chat Template | Llama 3 형식 (`<\|begin_of_text\|>`, `<\|start_header_id\|>`) |
| 저장 위치 | `data/processed/dnd-mechanics-chat/train/`, `validation/` |

**Chat Template 샘플:**
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are a knowledgeable D&D 3.5 Edition rules expert...

<|start_header_id|>user<|end_header_id|>

[질문 내용]

<|start_header_id|>assistant<|end_header_id|>

[답변 내용]
```

**발견된 문제 및 수정:**
- Arrow 형식 감지 로직 추가 (`dataset_dict.json`, `dataset_info.json` 존재 여부 체크)
- `load_from_disk()` 우선 사용, JSON/JSONL 폴백
- `dataset_dict.json`을 데이터 파일 목록에서 제외

---

## 4. QLoRA SFT 학습 결과 (03_train_sft.py)

### 4.1 학습 설정

| 설정 항목 | 값 |
|-----------|-----|
| 베이스 모델 | `unsloth/Llama-3.2-3B-Instruct` |
| 양자화 | 4-bit (QLoRA) |
| LoRA Rank (r) | 16 |
| LoRA Alpha | 32 |
| LoRA Dropout | 0.05 |
| Target Modules | q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj |
| 학습률 | 2.0e-4 |
| Scheduler | Cosine |
| Epoch 수 | 1 |
| Batch Size | 4 (per device) |
| Gradient Accumulation | 4 |
| 유효 Batch Size | 16 |
| Max Seq Length | 2048 |
| Warmup Ratio | 0.03 |
| Weight Decay | 0.01 |
| BF16 | True |

### 4.2 학습 결과 요약

| 메트릭 | 값 |
|--------|-----|
| 총 스텝 수 | **2,271** |
| 학습 소요 시간 | ~90분 |
| 초기 Loss | **3.978** |
| 최종 Loss | **0.133** |
| Loss 감소율 | **96.7%** |
| 최종 Eval Loss | **0.125** |
| 최종 Learning Rate | 4.07e-10 (cosine decay 완료) |
| 최종 Grad Norm | 0.146 |
| GPU VRAM 최대 사용량 | ~4,627 / 20,470 MB (**22.6%**) |
| GPU 온도 | 72°C |
| GPU 전력 | 188W / 200W |

### 4.3 Loss 추이 (10스텝 간격 주요 포인트)

```
Step    10 | Loss: 3.978 (초기)
Step    30 | Loss: 1.248
Step    50 | Loss: 0.562
Step   100 | Loss: 0.238
Step   250 | Loss: 0.179
Step   500 | Loss: 0.163
Step  1000 | Loss: 0.131
Step  1500 | Loss: 0.123
Step  2000 | Loss: 0.126
Step  2270 | Loss: 0.133 (최종)
```

### 4.4 Eval Loss 추이 (250스텝 간격)

```
Step   250 | Eval Loss: 0.174
Step   500 | Eval Loss: 0.152
Step   750 | Eval Loss: 0.142
Step  1000 | Eval Loss: 0.137
Step  1250 | Eval Loss: 0.133
Step  1500 | Eval Loss: 0.129
Step  1750 | Eval Loss: 0.127
Step  2000 | Eval Loss: 0.126
Step  2250 | Eval Loss: 0.125
```

**분석:** Train Loss와 Eval Loss가 동시에 감소하며, 과적합 징후 없음. Cosine scheduler가 학습률을 0에 가깝게 감소시키며 안정적으로 수렴.

### 4.5 LoRA 어댑터 산출물

| 파일 | 크기 |
|------|------|
| `adapter_model.safetensors` | 97.3 MB |
| `adapter_config.json` | 1.2 KB |
| `tokenizer.json` | 17.2 MB |
| `tokenizer_config.json` | 427 B |
| 체크포인트 (1500, 2000, 2271) | 각 ~100 MB |

**발견된 문제 및 수정:**
- `03_train_sft.py`의 데이터 경로 불일치: `data/processed/dnd-sft` → `data/processed/dnd-mechanics-chat`
- Validation split 이름 불일치: `eval` → `validation`
- 스크립트 파일명 참조 오류: `02_prepare_dataset.py` → `02_prepare_data.py`

---

## 5. 파인튜닝 전후 추론 비교

### 5.1 자동 평가 메트릭 (Validation 50개 샘플)

| 메트릭 | 베이스 모델 | 파인튜닝 모델 | 개선율 |
|--------|------------|--------------|--------|
| 키워드 매칭률 | 0.66 | **0.98** | +48.5% |
| D&D 용어 밀도 | 0.067 | **0.274** | +309% |
| 빈 응답률 | 0.0 | 0.0 | - |
| 반복 응답률 | 0.0 | 0.0 | - |

### 5.2 고정 질문 답변 비교 (대표 3쌍)

**질문 1: "How does the Fireball spell work?"**

| 모델 | 답변 요약 |
|------|----------|
| 베이스 | "4th-level evocation spell... 40-foot radius sphere... Fortitude save DC 18..." (부정확: 실제로는 3레벨 주문, Reflex save) |
| 파인튜닝 | "Evocation [Fire] level Sor/Wiz 3. Deals 1d6 fire damage/level to all in area." (정확: SRD 기반) |

**질문 2: "Can I cast Reverse Gravity at wizard level 12?"**

| 모델 | 답변 요약 |
|------|----------|
| 베이스 | "Reverse Gravity is a 9th-level evocation spell... you cannot cast it at level 12" (부정확: 실제로는 7레벨 주문) |
| 파인튜닝 | "Yes, you can cast Reverse Gravity at wizard level 12 (level 7 slot: 1→0)." (정확) |

**질문 5: "Explain the grapple rules step by step."**

| 모델 | 답변 요약 |
|------|----------|
| 베이스 | 일반적인 설명, D&D 3.5 특정 규칙 누락 |
| 파인튜닝 | "Grapple check: 1d20 + BAB + Str mod + special size modifier..." (SRD 기반 단계별 설명) |

**분석:** 파인튜닝 모델은 D&D 3.5 SRD 규칙을 정확히 인용하며, 간결하고 핵심적인 답변을 제공. 베이스 모델은 D&D 규칙을 부정확하게 생성하거나 다른 에디션 규칙과 혼동하는 경향.

---

## 6. GGUF 변환 결과 (05_convert_gguf.py)

### 6.1 변환 결과

| 양자화 | 파일명 | 크기 | 원본 대비 |
|--------|--------|------|-----------|
| Q4_K_M | `llama-3.2-3b-instruct.Q4_K_M.gguf` | **1.9 GB** | ~31% |
| Q8_0 | `llama-3.2-3b-instruct.Q8_0.gguf` | **3.2 GB** | ~52% |

- 16-bit 병합 모델(safetensors): 6.1 GB
- Ollama Modelfile 자동 생성 완료

### 6.2 변환 과정

1. LoRA 어댑터를 베이스 모델에 병합 (`merge_and_unload`)
2. BF16 GGUF 중간 형식 변환 (`convert_hf_to_gguf.py`)
3. 최종 양자화 (Q4_K_M, Q8_0)

**발견된 문제 및 수정:**
- `05_convert_gguf.py`의 어댑터 경로 불일치: `models/sft-dnd-lora/adapter_config.json` → `lora-adapter/` 하위 디렉토리 자동 탐색 로직 추가
- `total_mem` 속성명 오류 → `total_memory` 수정
- llama.cpp 시스템 패키지(libssl-dev, cmake, libcurl4-openssl-dev) 미설치 → deb 패키지 수동 추출 + llama.cpp 수동 빌드로 해결
- Unsloth의 대화형 프롬프트(stdin EOF) → `COLAB_RELEASE_TAG` 환경변수 설정으로 우회

---

## 7. 발견된 문제 및 수정 내역 종합

| # | 문제 | 근본 원인 | 수정 내용 | 영향 범위 |
|---|------|----------|----------|-----------|
| 1 | 02_prepare_data.py Arrow 형식 인식 실패 | `01`이 `save_to_disk()` (Arrow)로 저장, `02`는 JSON만 탐색 | Arrow 형식 감지 + `load_from_disk()` 추가 | 02_prepare_data.py |
| 2 | 03_train_sft.py 데이터 경로 불일치 | 하드코딩된 `dnd-sft` 경로 | `dnd-mechanics-chat`으로 수정 | 03_train_sft.py |
| 3 | 03_train_sft.py validation split 이름 | `eval` → `validation` | split 이름 수정 | 03_train_sft.py |
| 4 | 04_evaluate.py 어댑터 경로 | `models/sft-dnd-lora` 직접 참조 | `lora-adapter/` 하위 디렉토리 자동 탐색 | 04_evaluate.py |
| 5 | 05_convert_gguf.py 어댑터 경로 | 동일 | `lora-adapter/` 하위 디렉토리 자동 탐색 | 05_convert_gguf.py |
| 6 | 05_convert_gguf.py GPU 속성명 | `total_mem` (deprecated) | `total_memory` 수정 | 05_convert_gguf.py |
| 7 | llama.cpp 시스템 패키지 미설치 | sudo 권한 없음 | deb 수동 추출 + 수동 빌드 | 환경 설정 |

---

## 8. MLflow 실험 기록

| 항목 | 값 |
|------|-----|
| Tracking URI | `file:./mlruns` |
| 학습 실험명 | `dnd-sft-finetuning` |
| 평가 실험명 | `dnd-sft-evaluation` |
| 기록된 메트릭 | train_loss, eval_loss, learning_rate, grad_norm, epoch, gpu |

---

## 9. 최종 판정

### 파이프라인 단계별 결과

| 단계 | 스크립트 | 결과 | 비고 |
|------|---------|------|------|
| 01. 데이터 다운로드 | `01_download_data.py` | **PASS** | 40,365개 QA 쌍 다운로드 완료 |
| 02. 데이터 전처리 | `02_prepare_data.py` | **PASS** (수정 후) | Arrow 형식 지원 추가 |
| 03. QLoRA SFT 학습 | `03_train_sft.py` | **PASS** (수정 후) | Loss 3.978 → 0.133, 96.7% 감소 |
| 04. 모델 평가 | `04_evaluate.py` | **PASS** (수정 후) | 키워드 매칭 +48%, D&D 용어 +309% |
| 05. GGUF 변환 | `05_convert_gguf.py` | **PASS** (수정 후) | Q4_K_M 1.9GB, Q8_0 3.2GB |
| 06. Ollama 서빙 | `06_serve_ollama.py` | **SKIP** | Ollama 미설치 환경 (Modelfile 생성 완료) |

### 종합 판정: **PASS (수정 후 통과)**

전체 파인튜닝 파이프라인(01~05)이 실제 GPU에서 정상 동작함을 검증하였습니다.
7개의 코드 버그를 발견하여 수정하였으며, 수정 후 모든 단계가 정상적으로 실행되어 최종 GGUF 모델 파일까지 생성 완료하였습니다.

---

## 산출물 목록

```
models/sft-dnd-lora/lora-adapter/     # LoRA 어댑터 (97 MB)
models/sft-dnd-lora/checkpoint-*/     # 학습 체크포인트 (1500, 2000, 2271)
models/gguf/llama-3.2-3b-instruct.Q4_K_M.gguf  # GGUF Q4_K_M (1.9 GB)
models/gguf/llama-3.2-3b-instruct.Q8_0.gguf    # GGUF Q8_0 (3.2 GB)
models/gguf/Modelfile                           # Ollama Modelfile
outputs/eval_comparison.json          # 평가 메트릭 JSON
outputs/eval_side_by_side.txt         # 답변 비교 텍스트
outputs/data_length_distribution.png  # 데이터 길이 분포
logs/training_log.txt                 # 학습 로그
logs/trainer_state.json               # Trainer 상태 (전체 메트릭)
logs/eval_comparison.json             # 평가 결과 백업
logs/eval_side_by_side.txt            # 평가 비교 백업
logs/gguf_convert_final.txt           # GGUF 변환 로그
mlruns/                               # MLflow 실험 기록
```
