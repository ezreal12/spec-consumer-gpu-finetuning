# 인수인계 문서: Consumer GPU Fine-Tuning Pipeline E2E 검증

**작업일:** 2026-03-05
**작업자:** Claude (AI Assistant)
**프로젝트 경로:** `/workspace/spec-consumer-gpu-finetuning`

---

## 목차

1. [프로젝트 개요](#1-프로젝트-개요)
2. [작업 배경 및 목적](#2-작업-배경-및-목적)
3. [작업 과정 상세](#3-작업-과정-상세)
4. [코드 수정 내역](#4-코드-수정-내역)
5. [파인튜닝 실행 결과](#5-파인튜닝-실행-결과)
6. [모델 평가 결과](#6-모델-평가-결과)
7. [GGUF 변환 결과](#7-gguf-변환-결과)
8. [저장된 파일 목록](#8-저장된-파일-목록)
9. [알려진 이슈 및 주의사항](#9-알려진-이슈-및-주의사항)
10. [다음 개발자를 위한 가이드](#10-다음-개발자를-위한-가이드)

---

## 1. 프로젝트 개요

Consumer GPU(NVIDIA RTX A4500 20GB) 한 장으로 오픈소스 LLM(Llama 3.2 3B)을 QLoRA 기법으로 파인튜닝하여 D&D 3.5 규칙 전문가 모델을 만드는 엔드투엔드 파이프라인 프로젝트입니다.

### 파이프라인 구조

```
01_download_data.py  → 02_prepare_data.py  → 03_train_sft.py  → 04_evaluate.py  → 05_convert_gguf.py  → 06_serve_ollama.py
(데이터 다운로드)       (전처리/Chat Template)  (QLoRA SFT 학습)    (베이스 vs 파인튜닝)  (GGUF 포맷 변환)      (Ollama 서빙)
```

### 기술 스택

| 핵심 기술 | 버전 | 역할 |
|-----------|------|------|
| Unsloth | 2026.3.3 | 2x 빠른 QLoRA 학습 최적화 |
| TRL (SFTTrainer) | 0.18.1 | SFT 학습 프레임워크 |
| PEFT | 0.18.1 | LoRA 어댑터 관리 |
| bitsandbytes | 0.46.0 | 4-bit 양자화 |
| Transformers | 5.2.0 | 모델/토크나이저 |
| PyTorch | 2.10.0+cu128 | 딥러닝 프레임워크 |
| MLflow | - | 실험 추적 |
| llama.cpp | latest | GGUF 변환 |

### 검증 환경

| 항목 | 값 |
|------|-----|
| GPU | NVIDIA RTX A4500 (20GB VRAM) |
| CUDA Toolkit | 12.8 |
| GPU Driver | 580.126.20 |
| Python | 3.11.10 |
| OS | Linux 6.8.0-101-generic (Ubuntu) |

---

## 2. 작업 배경 및 목적

### 사용자 요청

1. **E2E 검증 수행**: 전체 파인튜닝 파이프라인(01~06)을 실제 GPU에서 실행하여 각 단계의 정상 동작을 엄격히 검증
2. **검증-디버깅-검증 패턴**: 오류 발생 시 근본 원인을 파악하여 수정 후 재검증
3. **실제 데이터 기반 보고서**: 파인튜닝 과정, 예상 결과, 데이터셋 유효성 검증 등 실제 내용만 포함
4. **전체 산출물 백업**: 모델, 로그, 터미널 Output 등 모든 내용을 프로젝트 루트에 저장

### 작성된 계획 문서

- `docs/plans/2026-03-05-e2e-verification.md` — 7개 태스크로 구성된 E2E 검증 플랜

---

## 3. 작업 과정 상세

### 3.1 Task 1: 환경 설정 및 패키지 설치 검증

**실행:** `pip install -r requirements.txt` + 핵심 패키지 import 검증

**결과:** 모든 패키지 import 성공, CUDA available: True

**소요 시간:** ~5분

### 3.2 Task 2: 데이터 다운로드 검증 (01_download_data.py)

**실행:** `python scripts/01_download_data.py`

**결과:**
- HuggingFace에서 `m0no1/dnd-mechanics-dataset` 다운로드 완료
- **40,365개** QA 쌍 (Alpaca 형식: instruction, input, output)
- Arrow 형식으로 `data/raw/dnd-mechanics/`에 저장
- `outputs/data_length_distribution.png` 히스토그램 생성

**Exit code:** 0 (정상)

### 3.3 Task 3: 데이터 전처리 검증 (02_prepare_data.py)

**1차 실행:** Exit code 1 (실패)

**근본 원인:** `01_download_data.py`는 `save_to_disk()` (Arrow 형식)으로 저장하는데, `02_prepare_data.py`는 JSON/JSONL 파일만 탐색하여 데이터를 인식하지 못함. 또한 `dataset_dict.json` 메타데이터 파일을 데이터 파일로 잘못 인식하여 파싱 실패.

**수정 내용:**
1. Arrow 형식 감지 로직 추가 (`dataset_dict.json`, `dataset_info.json`, `train/` 하위 디렉토리 존재 여부 체크)
2. `load_from_disk()` 우선 사용, JSON/JSONL 폴백 로직
3. `dataset_dict.json`을 JSON 데이터 파일 목록에서 제외

**2차 실행:** Exit code 0 (정상)

**결과:**
- Train: **36,328개** (90.0%)
- Validation: **4,037개** (10.0%)
- Llama 3 Chat Template 변환 완료 (`<|begin_of_text|>`, `<|start_header_id|>system/user/assistant<|end_header_id|>`)

### 3.4 Task 4: QLoRA SFT 학습 실행 (03_train_sft.py)

**사전 수정:**
- 데이터 경로: `data/processed/dnd-sft` → `data/processed/dnd-mechanics-chat`
- Validation split 이름: `eval` → `validation`
- 스크립트 파일명 참조: `02_prepare_dataset.py` → `02_prepare_data.py`
- `configs/train_sft.yaml`에 `dataset_dir` 필드 추가
- E2E 검증용으로 `num_train_epochs: 3` → `1`로 임시 변경

**실행:** `python scripts/03_train_sft.py` (백그라운드, ~90분 소요)

**학습 설정:**

```yaml
model_name: "unsloth/Llama-3.2-3B-Instruct"
max_seq_length: 2048
load_in_4bit: true        # QLoRA (4-bit 양자화)
lora_r: 16                # LoRA rank
lora_alpha: 32            # LoRA alpha
lora_dropout: 0.05
target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
num_train_epochs: 1       # E2E 검증용 (원래 3)
per_device_train_batch_size: 4
gradient_accumulation_steps: 4  # 유효 batch size = 16
learning_rate: 2.0e-4
lr_scheduler_type: "cosine"
warmup_ratio: 0.03
bf16: true
```

**결과:** Exit code 0 (정상)

**학습 메트릭:**

| 메트릭 | 값 |
|--------|-----|
| 총 스텝 | 2,271 |
| 초기 Loss | 3.978 |
| 최종 Loss | 0.133 |
| Loss 감소율 | **96.7%** |
| 최종 Eval Loss | 0.125 |
| GPU VRAM 최대 사용량 | 4,627 / 20,470 MB (22.6%) |
| GPU 온도 | 72C |
| GPU 전력 | 188W / 200W |

**Loss 추이 (주요 포인트):**

```
Step    10 → Loss: 3.978   (초기)
Step    50 → Loss: 0.562   (급감)
Step   100 → Loss: 0.238
Step   250 → Loss: 0.179   | Eval Loss: 0.174
Step   500 → Loss: 0.163   | Eval Loss: 0.152
Step  1000 → Loss: 0.131   | Eval Loss: 0.137
Step  1500 → Loss: 0.123   | Eval Loss: 0.129
Step  2000 → Loss: 0.126   | Eval Loss: 0.126
Step  2250 → Loss: 0.121   | Eval Loss: 0.125 (최소)
Step  2271 → 학습 완료      | Train Loss (avg): 0.185
```

**분석:** Train Loss와 Eval Loss가 동시에 꾸준히 감소하여 과적합 없이 안정적으로 수렴. Cosine scheduler가 학습률을 0에 가깝게 감소시키며 학습 종료.

### 3.5 Task 5: 모델 평가 검증 (04_evaluate.py)

**1차 실행:** Exit code 1 (실패)

**근본 원인:** `load_finetuned_model()` 함수가 `models/sft-dnd-lora`를 직접 `FastLanguageModel.from_pretrained()`에 전달하지만, 실제 어댑터 파일(`adapter_config.json`, `adapter_model.safetensors`)은 `models/sft-dnd-lora/lora-adapter/` 하위에 존재.

**수정 내용:** `load_finetuned_model()` 함수에 `lora-adapter/` 하위 디렉토리 자동 탐색 로직 추가. `os.path.join(adapter_path, "lora-adapter", "adapter_config.json")` 존재 시 해당 경로 사용.

**2차 실행:** Exit code 0 (정상), ~10분 소요

**결과:** 50개 Validation 샘플 + 10개 고정 질문으로 베이스 vs 파인튜닝 모델 비교

### 3.6 Task 6: GGUF 변환 검증 (05_convert_gguf.py)

**1차 실행:** 실패 — 동일한 어댑터 경로 문제

**수정 1:** `LORA_MODEL_DIR` 변수에 `lora-adapter/` 하위 디렉토리 자동 탐색 추가

**수정 2:** `torch.cuda.get_device_properties(0).total_mem` → `total_memory` 수정 (PyTorch 2.10 API 변경)

**2차~4차 실행:** 실패 — Unsloth가 llama.cpp 빌드에 필요한 시스템 패키지(libssl-dev, cmake, libcurl4-openssl-dev) 설치 시 `sudo` 권한 없음 + 대화형 `input()` 프롬프트에서 stdin EOF 발생

**해결 과정:**
1. `pip install cmake` — cmake 설치 성공
2. `apt-get download libssl-dev libcurl4-openssl-dev` — deb 패키지 다운로드
3. `dpkg-deb -x` — 헤더 파일을 `/tmp/usr_local/`에 수동 추출
4. `git clone llama.cpp` + `cmake .. && make` — 추출한 헤더로 llama.cpp 수동 빌드
5. `COLAB_RELEASE_TAG=fake` 환경변수 설정 — Unsloth의 대화형 프롬프트 우회
6. `UNSLOTH_LLAMA_CPP_PATH` 설정 — 수동 빌드한 llama.cpp 경로 지정

**최종 실행:** 성공 — Q4_K_M (1.9GB) + Q8_0 (3.2GB) GGUF 파일 생성

### 3.7 Task 7: E2E 검증 보고서 생성

`docs/reports/e2e-verification-report.md` 작성 완료. 전체 파이프라인 실행 결과, 메트릭, 발견된 문제/수정 내역, 최종 판정 포함.

**최종 복원:** `configs/train_sft.yaml`의 `num_train_epochs`를 E2E 검증용 `1`에서 원래 `3`으로 복원.

---

## 4. 코드 수정 내역

### 4.1 `scripts/02_prepare_data.py` — Arrow 형식 지원 추가

**변경 위치:** `load_raw_data()` 함수

**변경 내용:**
- `from datasets import load_from_disk` import 추가
- Arrow 형식 감지 블록 추가: `dataset_dict.json`, `dataset_info.json`, `train/` 하위 디렉토리 존재 시 `load_from_disk()` 사용
- JSON/JSONL 폴백 로직 유지
- `dataset_dict.json`을 데이터 파일 목록에서 제외하는 필터 추가
- 스크립트 파일명 참조: `03_train.py` → `03_train_sft.py`

**영향:** 01 스크립트의 Arrow 형식 출력을 02 스크립트가 정상적으로 읽을 수 있게 됨

### 4.2 `scripts/03_train_sft.py` — 데이터 경로 및 split 이름 수정

**변경 내용:**
- 데이터 경로: `data/processed/dnd-sft` → `data/processed/dnd-mechanics-chat`
- Validation split 이름: `eval` → `validation`
- 스크립트 파일명 참조(2곳): `02_prepare_dataset.py` → `02_prepare_data.py`

### 4.3 `scripts/04_evaluate.py` — LoRA 어댑터 경로 자동 탐색

**변경 위치:** `load_finetuned_model()` 함수 (112~157행 → 112~166행)

**변경 내용:**
```python
# 변경 전
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=adapter_path,  # "models/sft-dnd-lora" 직접 전달
    ...
)

# 변경 후
actual_path = adapter_path
lora_subdir = os.path.join(adapter_path, "lora-adapter")
if os.path.exists(os.path.join(lora_subdir, "adapter_config.json")):
    actual_path = lora_subdir
elif not os.path.exists(os.path.join(adapter_path, "adapter_config.json")):
    # 에러 처리
    sys.exit(1)

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=actual_path,  # 실제 어댑터 경로 사용
    ...
)
```

**변경 위치:** `main()` 함수 내 validation 데이터 로드 경로

**변경 내용:** 하드코딩된 `data/processed/val` → config 기반 경로 (`config.get("dataset_dir")`)

### 4.4 `scripts/05_convert_gguf.py` — 어댑터 경로 + GPU 속성 수정

**변경 1:** `LORA_MODEL_DIR` 변수 (48행)
```python
# 변경 전
LORA_MODEL_DIR = PROJECT_ROOT / "models" / "sft-dnd-lora"

# 변경 후
_base_lora_dir = PROJECT_ROOT / "models" / "sft-dnd-lora"
_lora_subdir = _base_lora_dir / "lora-adapter"
LORA_MODEL_DIR = _lora_subdir if (_lora_subdir / "adapter_config.json").exists() else _base_lora_dir
```

**변경 2:** GPU 메모리 속성 (164행)
```python
# 변경 전
gpu_memory = torch.cuda.get_device_properties(0).total_mem / (1024 ** 3)

# 변경 후
gpu_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
```

### 4.5 `configs/train_sft.yaml` — dataset_dir 추가 + epochs 복원

**추가:** `dataset_dir: "data/processed/dnd-mechanics-chat"` (line 123)
**변경:** `num_train_epochs: 3` (E2E 검증 후 원래 값으로 복원)

### 4.6 `configs/eval.yaml` — dataset_dir 추가

**추가:** `dataset_dir: "data/processed/dnd-mechanics-chat"` (line 44)

### 수정 요약 테이블

| # | 파일 | 문제 | 수정 | 근본 원인 |
|---|------|------|------|----------|
| 1 | `02_prepare_data.py` | Arrow 형식 인식 실패 | `load_from_disk()` 지원 추가 | 01↔02 간 데이터 형식 불일치 |
| 2 | `03_train_sft.py` | 데이터 경로 불일치 | `dnd-mechanics-chat` 경로 수정 | 하드코딩된 잘못된 경로 |
| 3 | `03_train_sft.py` | validation split 이름 | `eval` → `validation` | 02 스크립트와 이름 불일치 |
| 4 | `04_evaluate.py` | 어댑터 경로 불일치 | `lora-adapter/` 자동 탐색 | 03의 저장 구조와 불일치 |
| 5 | `04_evaluate.py` | validation 데이터 경로 | config 기반 경로 사용 | 하드코딩된 잘못된 경로 |
| 6 | `05_convert_gguf.py` | 어댑터 경로 불일치 | `lora-adapter/` 자동 탐색 | 위와 동일 |
| 7 | `05_convert_gguf.py` | GPU 속성명 오류 | `total_mem` → `total_memory` | PyTorch API 변경 |

---

## 5. 파인튜닝 실행 결과

### 5.1 학습 설정 (실제 사용된 값)

```
모델: unsloth/Llama-3.2-3B-Instruct (4-bit QLoRA)
데이터: D&D 3.5 Mechanics (36,328 train / 4,037 validation)
LoRA: r=16, alpha=32, dropout=0.05, 7개 target modules
학습: 1 epoch, batch=4, grad_accum=4, lr=2e-4, cosine, bf16
총 스텝: 2,271 (36,328 / 16 = 2,270.5 → 2,271)
```

### 5.2 학습 Loss 전체 데이터 (10스텝 간격)

로그 파일 `logs/training_log.txt`에 전체 227개 스텝의 loss, learning_rate, grad_norm, epoch 값이 기록되어 있습니다.

전체 trainer state (JSON): `logs/trainer_state.json` — 236개 로그 엔트리, 체크포인트 정보, best_metric 포함.

### 5.3 Eval Loss 전체 데이터 (250스텝 간격)

```
Step   250 → Eval Loss: 0.17447  (Runtime: 118.2s, 34.2 samples/sec)
Step   500 → Eval Loss: 0.15168
Step   750 → Eval Loss: 0.14230
Step  1000 → Eval Loss: 0.13674
Step  1250 → Eval Loss: 0.13311
Step  1500 → Eval Loss: 0.12936
Step  1750 → Eval Loss: 0.12705
Step  2000 → Eval Loss: 0.12563
Step  2250 → Eval Loss: 0.12520  (Best)
```

### 5.4 GPU 리소스 사용

- **VRAM**: 최대 ~4,627 MB / 20,470 MB (**22.6%** 사용)
- **전력**: 188W / 200W max
- **온도**: 72C (안전 범위)
- **사용률**: GPU 활용률은 학습 중 지속적으로 높았으나, VRAM은 여유로움
- **분석**: RTX 3060 12GB에서도 충분히 실행 가능한 수준

---

## 6. 모델 평가 결과

### 6.1 자동 평가 메트릭 (Validation 50개 샘플)

| 메트릭 | 베이스 모델 | 파인튜닝 모델 | 변화 |
|--------|------------|--------------|------|
| 키워드 매칭률 | 0.66 (66%) | **0.98 (98%)** | +48.5% |
| D&D 용어 밀도 | 0.067 | **0.274** | +309% |
| 빈 응답률 | 0.0% | 0.0% | - |
| 반복 응답률 | 0.0% | 0.0% | - |

### 6.2 고정 질문 10개 답변 비교 (대표 예시)

**Q1: "How does the Fireball spell work?"**
- 베이스: "4th-level evocation spell... Fortitude save DC 18" (부정확 — 실제로는 3레벨, Reflex save)
- 파인튜닝: "Evocation [Fire] level Sor/Wiz 3. Deals 1d6 fire damage/level to all in area." (SRD 정확 인용)

**Q2: "Can I cast Reverse Gravity at wizard level 12?"**
- 베이스: "9th-level evocation spell... you cannot cast it" (부정확 — 실제로는 7레벨)
- 파인튜닝: "Yes, you can cast Reverse Gravity at wizard level 12 (level 7 slot)" (정확)

**Q3: "What is the AC bonus from a Tower Shield?"**
- 베이스: "+2 bonus to AC" (부정확)
- 파인튜닝: "+4 to AC" (정확 — SRD 기준)

**분석:**
- 파인튜닝 모델은 D&D 3.5 SRD 규칙을 정확하게 인용하며 간결한 답변 제공
- 베이스 모델은 규칙을 부정확하게 생성하거나 다른 에디션과 혼동하는 경향
- 단, 일부 질문(Q4, Q6, Q7)에서 파인튜닝 모델의 답변이 지나치게 축약되는 경향 관찰
- epoch 수를 늘리면(현재 1 → 설정값 3) 더 풍부한 답변 생성 가능

### 6.3 평가 결과 파일

- `outputs/eval_comparison.json` — 전체 메트릭 + 10개 질문 답변 비교 (JSON)
- `outputs/eval_side_by_side.txt` — 사이드바이사이드 텍스트 비교
- `logs/eval_output.txt` — 평가 스크립트 전체 터미널 출력

---

## 7. GGUF 변환 결과

### 7.1 변환 결과

| 양자화 | 파일명 | 크기 | 원본(16bit) 대비 |
|--------|--------|------|-----------------|
| Q4_K_M | `llama-3.2-3b-instruct.Q4_K_M.gguf` | **1.9 GB** | ~31% |
| Q8_0 | `llama-3.2-3b-instruct.Q8_0.gguf` | **3.2 GB** | ~52% |
| 16-bit 병합 | `model-00001/00002-of-00002.safetensors` | 6.1 GB | 100% |

### 7.2 Ollama Modelfile

`models/gguf/Modelfile` 자동 생성됨. Llama 3 Chat Template + stop tokens 포함.

### 7.3 환경 특이사항 (GGUF 변환)

이 환경에서는 `sudo` 바이너리가 없어 시스템 패키지 설치가 불가능합니다. GGUF 변환 시 다음 우회 방법을 사용했습니다:

1. `apt-get download` — deb 패키지 다운로드 (sudo 불필요)
2. `dpkg-deb -x` — 헤더 파일 `/tmp/usr_local/`에 추출
3. `git clone llama.cpp` + `cmake .. && make` — 수동 빌드 (`~/.unsloth/llama.cpp/`)
4. `COLAB_RELEASE_TAG=fake` — Unsloth의 대화형 프롬프트 우회
5. `UNSLOTH_LLAMA_CPP_PATH=~/.unsloth/llama.cpp` — 수동 빌드 경로 지정

**다른 환경에서 재실행 시:** `sudo apt-get install -y libssl-dev cmake libcurl4-openssl-dev` 후 정상적으로 `python scripts/05_convert_gguf.py` 실행 가능.

---

## 8. 저장된 파일 목록

### 8.1 모델 산출물

| 경로 | 설명 | 크기 |
|------|------|------|
| `models/sft-dnd-lora/lora-adapter/adapter_model.safetensors` | LoRA 어댑터 가중치 | 97.3 MB |
| `models/sft-dnd-lora/lora-adapter/adapter_config.json` | LoRA 설정 (r=16, alpha=32) | 1.2 KB |
| `models/sft-dnd-lora/lora-adapter/tokenizer.json` | 토크나이저 | 17.2 MB |
| `models/sft-dnd-lora/lora-adapter/tokenizer_config.json` | 토크나이저 설정 | 427 B |
| `models/sft-dnd-lora/lora-adapter/chat_template.jinja` | Chat Template | 3.8 KB |
| `models/sft-dnd-lora/checkpoint-1500/` | 체크포인트 (1500스텝) | ~100 MB |
| `models/sft-dnd-lora/checkpoint-2000/` | 체크포인트 (2000스텝) | ~100 MB |
| `models/sft-dnd-lora/checkpoint-2271/` | 최종 체크포인트 (trainer_state.json 포함) | ~100 MB |
| `models/gguf/llama-3.2-3b-instruct.Q4_K_M.gguf` | GGUF Q4_K_M 모델 | 1.9 GB |
| `models/gguf/llama-3.2-3b-instruct.Q8_0.gguf` | GGUF Q8_0 모델 | 3.2 GB |
| `models/gguf/Modelfile` | Ollama Modelfile | 1.9 KB |
| `models/gguf/model-00001-of-00002.safetensors` | 16-bit 병합 모델 (파트1) | 4.7 GB |
| `models/gguf/model-00002-of-00002.safetensors` | 16-bit 병합 모델 (파트2) | 1.4 GB |

### 8.2 데이터셋

| 경로 | 설명 | 크기 |
|------|------|------|
| `data/raw/dnd-mechanics/` | 원본 데이터 (Arrow 형식) | 34 MB |
| `data/processed/dnd-mechanics-chat/train/` | 학습 데이터 (36,328개) | ~45 MB |
| `data/processed/dnd-mechanics-chat/validation/` | 검증 데이터 (4,037개) | ~5 MB |

### 8.3 로그 및 평가 결과

| 경로 | 설명 | 크기 |
|------|------|------|
| `logs/training_log.txt` | 학습 loss/lr/grad_norm 로그 (파싱) | 19 KB |
| `logs/trainer_state.json` | Trainer 전체 상태 (236개 엔트리) | 45 KB |
| `logs/eval_output.txt` | 평가 스크립트 전체 터미널 출력 | 184 KB |
| `logs/eval_comparison.json` | 평가 메트릭 JSON (백업) | 12 KB |
| `logs/eval_side_by_side.txt` | 답변 비교 텍스트 (백업) | 13 KB |
| `logs/gguf_convert_final.txt` | GGUF 변환 성공 로그 | 78 KB |
| `logs/gguf_convert_output.txt` | GGUF 변환 1차 시도 로그 | 84 KB |
| `logs/gguf_manual_convert.txt` | GGUF 수동 변환 시도 로그 | 77 KB |
| `outputs/eval_comparison.json` | 평가 메트릭 JSON (원본) | 12 KB |
| `outputs/eval_side_by_side.txt` | 답변 비교 텍스트 (원본) | 13 KB |
| `outputs/data_length_distribution.png` | 데이터 길이 분포 히스토그램 | 64 KB |
| `mlruns/` | MLflow 실험 기록 (학습 + 평가) | 8.9 MB |

### 8.4 문서

| 경로 | 설명 |
|------|------|
| `docs/plans/2026-03-05-e2e-verification.md` | E2E 검증 플랜 (7개 태스크) |
| `docs/reports/e2e-verification-report.md` | E2E 검증 결과 보고서 |
| `docs/reports/handover-report-2026-03-05.md` | 이 인수인계 문서 |

### 8.5 추가 생성물 (Unsloth 중복 출력)

| 경로 | 설명 | 비고 |
|------|------|------|
| `models/gguf_gguf/` | Unsloth가 `_gguf` 접미사로 생성한 중복 디렉토리 | `models/gguf/`에 복사 완료, 삭제 가능 |

---

## 9. 알려진 이슈 및 주의사항

### 9.1 LoRA 어댑터 저장 경로 구조

`03_train_sft.py`는 어댑터를 `models/sft-dnd-lora/lora-adapter/` 하위에 저장합니다. 다른 스크립트(04, 05)는 원래 `models/sft-dnd-lora/` 직접 경로를 기대했으나, 이번 수정으로 `lora-adapter/` 하위 디렉토리를 자동 탐색하도록 변경했습니다.

**향후 고려:** 03 스크립트의 저장 경로를 `models/sft-dnd-lora/`로 직접 변경하거나, config에서 어댑터 하위 경로를 명시적으로 지정하는 것이 더 깔끔합니다.

### 9.2 GGUF 변환 시 sudo 권한

현재 환경에서는 sudo가 없어 llama.cpp 수동 빌드가 필요했습니다. 일반 개발 환경에서는 `sudo apt-get install -y libssl-dev cmake libcurl4-openssl-dev` 후 정상 실행 가능합니다.

### 9.3 Unsloth GGUF 출력 경로

Unsloth의 `save_pretrained_gguf()`는 지정 경로에 `_gguf` 접미사를 추가합니다. `models/gguf`를 지정하면 `models/gguf_gguf/`에 파일이 생성됩니다. 05 스크립트 내부에서 후처리로 파일을 이동하거나, 경로 지정 시 이 점을 고려해야 합니다.

### 9.4 파인튜닝 모델 답변 품질

1 epoch만 학습한 결과, 일부 질문에서 답변이 지나치게 축약되는 경향이 있습니다. `configs/train_sft.yaml`의 `num_train_epochs: 3`으로 전체 학습하면 개선될 것으로 예상됩니다.

### 9.5 `torch.cuda.get_device_properties().total_mem` deprecation

PyTorch 2.10+에서는 `total_mem` 대신 `total_memory`를 사용해야 합니다. 05 스크립트에서 수정했지만, 다른 곳에서도 이 패턴이 있을 수 있습니다.

### 9.6 06_serve_ollama.py 미검증

Ollama가 이 환경에 설치되어 있지 않아 06 스크립트는 실행하지 않았습니다. GGUF 파일과 Modelfile은 생성 완료되어, Ollama 설치 후 다음 명령으로 서빙 가능합니다:

```bash
ollama create dnd-expert -f models/gguf/Modelfile
ollama run dnd-expert
```

---

## 10. 다음 개발자를 위한 가이드

### 10.1 전체 파이프라인 재실행

```bash
cd /workspace/spec-consumer-gpu-finetuning

# 1단계: 데이터 다운로드 (이미 data/raw/에 있으면 스킵 가능)
python scripts/01_download_data.py

# 2단계: 데이터 전처리
python scripts/02_prepare_data.py

# 3단계: QLoRA SFT 학습 (3 epoch, ~4시간 예상)
python scripts/03_train_sft.py

# 4단계: 모델 평가
python scripts/04_evaluate.py

# 5단계: GGUF 변환 (sudo 필요: apt-get install libssl-dev cmake libcurl4-openssl-dev)
python scripts/05_convert_gguf.py

# 6단계: Ollama 서빙 (Ollama 설치 필요)
python scripts/06_serve_ollama.py
```

### 10.2 학습 하이퍼파라미터 실험

`configs/train_sft.yaml` 파일만 수정하면 됩니다:

- **LoRA rank 비교**: `lora_r: 8` → `16` → `32` → `64`
- **학습률 비교**: `learning_rate: 1e-4` → `2e-4` → `5e-4`
- **Epoch 비교**: `num_train_epochs: 1` → `3` → `5`
- **VRAM 부족 시**: `per_device_train_batch_size: 2`, `gradient_accumulation_steps: 8`

### 10.3 MLflow 실험 결과 확인

```bash
mlflow ui --backend-store-uri file:./mlruns
# 브라우저에서 http://localhost:5000 접속
```

### 10.4 핵심 설정 파일 위치

| 파일 | 용도 |
|------|------|
| `configs/train_sft.yaml` | SFT 학습 하이퍼파라미터 (가장 중요) |
| `configs/eval.yaml` | 평가 설정 (샘플 수, 테스트 질문, 키워드) |
| `configs/train_dpo.yaml` | DPO 학습 설정 (확장) |
| `configs/serve.yaml` | Ollama 서빙 설정 |

### 10.5 디스크 공간 관리

현재 디스크 사용량이 큽니다. 정리 가능한 항목:

```bash
# 1. 중간 16-bit 병합 모델 삭제 (~6GB 절약)
rm models/gguf/model-00001-of-00002.safetensors models/gguf/model-00002-of-00002.safetensors

# 2. Unsloth 중복 GGUF 디렉토리 삭제 (~5GB 절약)
rm -rf models/gguf_gguf/

# 3. 오래된 체크포인트 삭제 (최종만 유지, ~200MB 절약)
rm -rf models/sft-dnd-lora/checkpoint-1500/ models/sft-dnd-lora/checkpoint-2000/
```

### 10.6 참고 문서

- `README.md` — 프로젝트 전체 가이드
- `docs/plans/2026-03-05-e2e-verification.md` — E2E 검증 플랜
- `docs/reports/e2e-verification-report.md` — E2E 검증 결과 보고서
- `research/` — 기술 조사 자료 (QLoRA, Unsloth, GGUF, MLflow 등)
