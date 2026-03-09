# E2E 검증 플랜: Consumer GPU Fine-Tuning Pipeline

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 전체 파인튜닝 파이프라인(01~06)을 실제 GPU에서 실행하여, 각 단계의 정상 동작/실제 결과/에러 여부를 엄격히 검증하고, 실행 결과를 포함한 E2E 검증 보고서를 생성한다.

**Architecture:** 순차적 파이프라인 검증 — 의존성 체인(01→02→03→04→05→06)을 따라 각 단계를 실행하고, 터미널 출력과 산출물을 검증한 후, 최종 보고서에 실제 데이터를 기록한다. 오류 발생 시 systematic-debugging 스킬로 근본 원인을 파악하여 수정 후 재검증한다.

**Tech Stack:** Python 3.11, PyTorch 2.4.1+cu124, Unsloth, TRL, PEFT, bitsandbytes, HuggingFace datasets/transformers, MLflow, NVIDIA RTX A4500 (20GB VRAM)

**검증 환경:**
- GPU: NVIDIA RTX A4500 20GB VRAM
- CUDA: 13.0
- Driver: 580.126.20
- Python: 3.11.10
- OS: Linux 6.8.0-101-generic

---

## Task Overview

| Task | 단계 | 검증 대상 | 성공 기준 |
|------|------|-----------|-----------|
| 1 | 환경 설정 | pip install, import 검증 | 모든 패키지 import 성공 |
| 2 | 데이터 다운로드 (01) | 스크립트 실행, 데이터 저장 | data/raw/dnd-mechanics/ 비어있지 않음 |
| 3 | 데이터 전처리 (02) | Chat Template 변환, 분할 | data/processed/dnd-mechanics-chat/train, validation 존재 |
| 4 | QLoRA SFT 학습 (03) | 실제 학습 실행, loss 감소 | models/sft-dnd-lora/ 에 어댑터 저장, loss 감소 확인 |
| 5 | 모델 평가 (04) | 베이스 vs 파인튜닝 비교 | outputs/ 에 평가 결과 저장, 파인튜닝 모델 우위 확인 |
| 6 | GGUF 변환 (05) | LoRA 병합 + GGUF 변환 | models/gguf/*.gguf 파일 생성 |
| 7 | 검증 보고서 생성 | 전체 결과 종합 | docs/reports/e2e-verification-report.md 생성 |

---

### Task 1: 환경 설정 및 패키지 설치

**Files:**
- 참조: `requirements.txt`

**Step 1: pip install 실행**

Run: `cd /workspace/spec-consumer-gpu-finetuning && pip install -r requirements.txt`
Expected: 모든 패키지 설치 성공 (exit code 0)

**Step 2: 핵심 패키지 import 검증**

```python
python3 -c "
import unsloth; print(f'unsloth: {unsloth.__version__}')
import trl; print(f'trl: {trl.__version__}')
import transformers; print(f'transformers: {transformers.__version__}')
import datasets; print(f'datasets: {datasets.__version__}')
import peft; print(f'peft: {peft.__version__}')
import bitsandbytes; print(f'bitsandbytes: {bitsandbytes.__version__}')
import torch; print(f'torch: {torch.__version__}')
print(f'CUDA available: {torch.cuda.is_available()}')
print(f'GPU: {torch.cuda.get_device_name(0)}')
import mlflow; print(f'mlflow: {mlflow.__version__}')
import rich; print(f'rich: {rich.__version__}')
import yaml; print('yaml: OK')
print('ALL IMPORTS OK')
"
```
Expected: "ALL IMPORTS OK" 출력, CUDA available: True

**Step 3: 오류 발생 시**

- unsloth 설치 실패: `pip install "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"` 시도
- bitsandbytes 실패: CUDA 버전 호환성 확인, `pip install bitsandbytes --no-cache-dir`
- torch CUDA 불일치: `pip install torch --index-url https://download.pytorch.org/whl/cu124`

---

### Task 2: 데이터 다운로드 검증 (01_download_data.py)

**Files:**
- 실행: `scripts/01_download_data.py`
- 산출물: `data/raw/dnd-mechanics/`

**Step 1: 스크립트 실행**

Run: `cd /workspace/spec-consumer-gpu-finetuning && python scripts/01_download_data.py`
Expected: 정상 종료 (exit code 0)

**Step 2: 산출물 검증**

```bash
# 데이터 디렉토리에 파일이 존재하는지 확인
ls -la data/raw/dnd-mechanics/
# 데이터셋 크기 확인 (40,365개 행 예상)
python3 -c "from datasets import load_from_disk; ds=load_from_disk('data/raw/dnd-mechanics'); print(f'행 수: {len(ds)}')"
```
Expected: 행 수 >= 40,000

**Step 3: 히스토그램 파일 생성 확인**

Run: `ls -la outputs/*.png 2>/dev/null || ls -la data/raw/*.png 2>/dev/null || echo 'NO_HISTOGRAM'`

**기록할 데이터:** 데이터셋 행 수, 컬럼 목록, 다운로드 소요 시간, 디스크 사용량

---

### Task 3: 데이터 전처리 검증 (02_prepare_data.py)

**Files:**
- 실행: `scripts/02_prepare_data.py`
- 산출물: `data/processed/dnd-mechanics-chat/train/`, `data/processed/dnd-mechanics-chat/validation/`

**Step 1: 스크립트 실행**

Run: `cd /workspace/spec-consumer-gpu-finetuning && python scripts/02_prepare_data.py`
Expected: 정상 종료 (exit code 0), Train/Validation 분할 통계 출력

**Step 2: 산출물 검증**

```bash
# train/validation 디렉토리 존재 확인
ls -la data/processed/dnd-mechanics-chat/
ls -la data/processed/dnd-mechanics-chat/train/
ls -la data/processed/dnd-mechanics-chat/validation/

# 데이터 로드 및 건수 확인
python3 -c "
from datasets import load_from_disk
train = load_from_disk('data/processed/dnd-mechanics-chat/train')
val = load_from_disk('data/processed/dnd-mechanics-chat/validation')
print(f'Train: {len(train)}개')
print(f'Validation: {len(val)}개')
print(f'Train 비율: {len(train)/(len(train)+len(val))*100:.1f}%')
print(f'샘플 컬럼: {train.column_names}')
print(f'첫 번째 샘플 일부:')
print(train[0]['text'][:300])
"
```
Expected:
- Train 비율 ~90%, Validation ~10%
- text 컬럼에 Llama 3 Chat Template 형식 포함 (`<|begin_of_text|>`, `<|start_header_id|>`)

**기록할 데이터:** Train/Validation 건수, 비율, 필터링 제거 건수, 샘플 텍스트

---

### Task 4: QLoRA SFT 학습 검증 (03_train_sft.py)

**Files:**
- 실행: `scripts/03_train_sft.py`
- 설정: `configs/train_sft.yaml`
- 산출물: `models/sft-dnd-lora/`

**중요:** 이 태스크는 실제 GPU에서 파인튜닝을 수행합니다. 예상 소요: 20~60분.

**Step 1: 학습 설정 확인 (빠른 검증용 조정 고려)**

configs/train_sft.yaml 에서 num_train_epochs를 확인합니다.
실제 E2E 검증이므로 최소 1 epoch 이상 실행하되, 시간 제약 시 아래 조정:
- `num_train_epochs: 1` (최소 검증)
- `save_steps: 200`
- `eval_steps: 100`

**Step 2: 학습 실행**

Run: `cd /workspace/spec-consumer-gpu-finetuning && python scripts/03_train_sft.py`
Expected:
- 모델 로딩 성공 메시지
- LoRA 어댑터 설정 출력
- 학습 진행 (loss 값 출력)
- 학습 완료 + 어댑터 저장

**Step 3: 산출물 검증**

```bash
# LoRA 어댑터 파일 확인
ls -la models/sft-dnd-lora/
# 필수 파일: adapter_config.json, adapter_model.safetensors (또는 .bin)
python3 -c "
import json
with open('models/sft-dnd-lora/adapter_config.json') as f:
    cfg = json.load(f)
print(f'LoRA rank: {cfg.get(\"r\", \"N/A\")}')
print(f'LoRA alpha: {cfg.get(\"lora_alpha\", \"N/A\")}')
print(f'Target modules: {cfg.get(\"target_modules\", \"N/A\")}')
"
```

**Step 4: 학습 메트릭 검증**

```bash
# MLflow 실험 기록 확인
ls -la mlruns/
python3 -c "
import mlflow
mlflow.set_tracking_uri('file:./mlruns')
runs = mlflow.search_runs(experiment_names=['dnd-sft-finetuning'])
if len(runs) > 0:
    print(f'실험 기록 수: {len(runs)}')
    print(runs[['run_id','status','metrics.train_loss']].head())
else:
    print('MLflow 실험 기록 없음')
"
```

**기록할 데이터:**
- 학습 시작/종료 시각, 소요 시간
- 초기 loss → 최종 loss (감소 확인)
- GPU VRAM 최대 사용량
- 학습 속도 (samples/sec)
- LoRA 어댑터 파일 크기
- 학습 전/후 추론 비교 (D&D 질문 3개 답변)

---

### Task 5: 모델 평가 검증 (04_evaluate.py)

**Files:**
- 실행: `scripts/04_evaluate.py`
- 설정: `configs/eval.yaml`
- 산출물: `outputs/eval_comparison.json`, `outputs/eval_side_by_side.txt`

**Step 1: 평가 실행**

Run: `cd /workspace/spec-consumer-gpu-finetuning && python scripts/04_evaluate.py`
Expected: 베이스 모델과 파인튜닝 모델 로딩 후 비교 평가 결과 출력

**Step 2: 산출물 검증**

```bash
ls -la outputs/
cat outputs/eval_comparison.json | python3 -m json.tool | head -40
head -100 outputs/eval_side_by_side.txt
```
Expected:
- eval_comparison.json 에 메트릭 수치 포함
- eval_side_by_side.txt 에 두 모델 답변 비교 포함

**Step 3: 파인튜닝 효과 확인**

```python
python3 -c "
import json
with open('outputs/eval_comparison.json') as f:
    data = json.load(f)
print(json.dumps(data, indent=2, ensure_ascii=False)[:1000])
"
```
Expected: 파인튜닝 모델이 키워드 매칭률, D&D 용어 밀도 등에서 베이스 모델 대비 개선

**기록할 데이터:** 전체 메트릭 비교표, 고정 질문 답변 비교 (최소 3쌍)

---

### Task 6: GGUF 변환 검증 (05_convert_gguf.py)

**Files:**
- 실행: `scripts/05_convert_gguf.py`
- 산출물: `models/gguf/*.gguf`, `models/gguf/Modelfile-*`

**Step 1: 변환 실행**

Run: `cd /workspace/spec-consumer-gpu-finetuning && python scripts/05_convert_gguf.py`
Expected: LoRA 병합 → GGUF 변환 (Q4_K_M, Q8_0) → Modelfile 생성

**Step 2: 산출물 검증**

```bash
ls -lh models/gguf/
cat models/gguf/Modelfile-q4_k_m 2>/dev/null || echo "NO_MODELFILE"
```
Expected:
- `.gguf` 파일 최소 1개 존재 (Q4_K_M 기준 ~2GB)
- Modelfile 생성 확인

**기록할 데이터:** GGUF 파일 크기(각 양자화별), 변환 소요 시간, Modelfile 내용

---

### Task 7: E2E 검증 보고서 생성

**Files:**
- 생성: `docs/reports/e2e-verification-report.md`

**내용:** Task 1~6의 모든 실제 실행 결과를 종합하여 보고서 작성.

보고서 구조:
```
1. 검증 환경 (GPU, CUDA, Python, 패키지 버전)
2. 데이터셋 검증 결과 (행 수, 컬럼, 샘플)
3. 전처리 검증 결과 (Train/Val 분할, Chat Template 변환)
4. 파인튜닝 실행 결과 (loss 곡선, VRAM 사용, 소요 시간)
5. 파인튜닝 전후 추론 비교 (D&D 질문 답변 대조)
6. 평가 메트릭 (키워드 매칭, D&D 용어 밀도 등)
7. GGUF 변환 결과 (파일 크기, 양자화 비교)
8. 발견된 문제 및 수정 내역
9. 최종 판정
```

Expected: 모든 섹션에 실제 데이터/터미널 출력 포함 (스크린샷 대신 텍스트)

---

## 오류 처리 프로토콜

각 Task에서 오류 발생 시:
1. **즉시 중단** — 다음 단계로 넘어가지 않음
2. **systematic-debugging 스킬 적용** — Phase 1: 근본 원인 조사
3. **서브에이전트 디스패치** — 독립적 문제는 병렬 수정
4. **수정 후 해당 Task 재실행** — 동일 검증 기준으로 재검증
5. **보고서에 문제/수정 내역 기록**
