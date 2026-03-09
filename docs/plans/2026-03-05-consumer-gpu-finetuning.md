# Consumer GPU Fine-Tuning Project Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** D&D 3.5 Mechanics 데이터셋으로 소비자 GPU에서 QLoRA SFT 파인튜닝 → 평가 → GGUF 변환 → 서빙까지 엔드투엔드 파이프라인을 구축하고, 초보자가 체험하며 학습할 수 있는 프로젝트를 완성한다.

**Architecture:** 번호 붙은 Python 스크립트(01~08)가 파이프라인의 각 단계를 담당하고, Makefile이 실행 진입점 역할을 한다. YAML 설정 파일로 하이퍼파라미터를 분리하여 스크립트 수정 없이 실험 가능. Docker Compose로 서빙/모니터링 스택 구성.

**Tech Stack:** Python 3.10+, Unsloth, TRL (SFTTrainer/DPOTrainer), bitsandbytes, PEFT, HuggingFace datasets/transformers, MLflow, DVC, lm-evaluation-harness, Ollama, Open-WebUI, vLLM, Prometheus, Grafana, Docker Compose

**Dataset:** `m0no1/dnd-mechanics-dataset` (40,365 Alpaca-format QA pairs, D&D 3.5 rules)

**Target Audience:** IT 기초 보유자 (Python/Linux OK, ML/LLM 처음) — 체험 → 감각 → 코드 읽기 순서로 학습

---

## Task Overview

| Task | Component | Files | Parallelizable |
|------|-----------|-------|----------------|
| 1 | Project Scaffolding | Makefile, requirements.txt, .env.example, configs/ | Yes |
| 2 | Data Download & Exploration | scripts/01_download_data.py | Yes |
| 3 | Data Preprocessing | scripts/02_prepare_data.py | Yes |
| 4 | QLoRA SFT Training | scripts/03_train_sft.py | Yes |
| 5 | Model Evaluation | scripts/04_evaluate.py | Yes |
| 6 | GGUF Conversion | scripts/05_convert_gguf.py | Yes |
| 7 | Ollama Serving | scripts/06_serve_ollama.py | Yes |
| 8 | DPO Training (Extension) | scripts/07_train_dpo.py | Yes |
| 9 | Automated Benchmark (Extension) | scripts/08_benchmark.py | Yes |
| 10 | Experiment Scripts | experiments/*.py | Yes |
| 11 | Docker Compose Stack | docker-compose.yml, monitoring/ | Yes |
| 12 | README | README.md | After all tasks |

---

### Task 1: Project Scaffolding

**Files:**
- Create: `Makefile`
- Create: `requirements.txt`
- Create: `.env.example`
- Create: `configs/train_sft.yaml`
- Create: `configs/train_dpo.yaml`
- Create: `configs/eval.yaml`
- Create: `configs/serve.yaml`

**Makefile targets:**
```
setup        - venv 생성 + pip install
download     - 01_download_data.py
prepare      - 02_prepare_data.py
train        - 03_train_sft.py
evaluate     - 04_evaluate.py
convert      - 05_convert_gguf.py
serve        - 06_serve_ollama.py
train-dpo    - 07_train_dpo.py (확장)
benchmark    - 08_benchmark.py (확장)
experiment-rank  - experiments/compare_rank.py
experiment-quant - experiments/compare_quant.py
stack-up     - docker compose up
stack-down   - docker compose down
all          - download → prepare → train → evaluate → convert → serve
clean        - 임시 파일 정리
```

**configs/train_sft.yaml:**
```yaml
# === 모델 설정 ===
model_name: "unsloth/Llama-3.2-3B-Instruct"  # 베이스 모델
max_seq_length: 2048
load_in_4bit: true

# === LoRA 설정 ===
lora_r: 16              # LoRA rank (실험: 8, 16, 32, 64)
lora_alpha: 32           # 보통 rank의 2배
lora_dropout: 0.05
target_modules: ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]

# === 학습 설정 ===
num_train_epochs: 3
per_device_train_batch_size: 4
gradient_accumulation_steps: 4
learning_rate: 2.0e-4
warmup_ratio: 0.03
weight_decay: 0.01
lr_scheduler_type: "cosine"
max_grad_norm: 1.0

# === 저장 설정 ===
output_dir: "models/sft-dnd-lora"
save_steps: 500
logging_steps: 10
eval_steps: 250
save_total_limit: 3

# === MLflow 설정 ===
mlflow_tracking_uri: "file:./mlruns"
mlflow_experiment_name: "dnd-sft-finetuning"
```

---

### Task 2: Data Download & Exploration

**Files:**
- Create: `scripts/01_download_data.py`

**기능:**
1. HuggingFace에서 `m0no1/dnd-mechanics-dataset` 다운로드
2. 데이터 구조 출력 (컬럼, 행 수, 예시 5개)
3. instruction 길이 분포 히스토그램 저장
4. `data/raw/` 디렉토리에 저장
5. 데이터 통계 출력 (총 행 수, 평균 길이, 최대 길이 등)

**핵심 코드 패턴:**
```python
from datasets import load_dataset
dataset = load_dataset("m0no1/dnd-mechanics-dataset", split="train")
dataset.save_to_disk("data/raw/dnd-mechanics")
```

---

### Task 3: Data Preprocessing

**Files:**
- Create: `scripts/02_prepare_data.py`

**기능:**
1. `data/raw/`에서 데이터 로드
2. Alpaca → Chat Template(Llama 3) 변환
3. Train/Validation 분할 (90/10)
4. 토큰 길이 필터링 (max_seq_length 초과 제거)
5. `data/processed/` 에 저장
6. 분할 통계 출력

**Chat Template 변환:**
```
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are a D&D 3.5 rules expert...<|eot_id|>
<|start_header_id|>user<|end_header_id|>
{instruction} {input}<|eot_id|>
<|start_header_id|>assistant<|end_header_id|>
{output}<|eot_id|>
```

---

### Task 4: QLoRA SFT Training

**Files:**
- Create: `scripts/03_train_sft.py`

**기능:**
1. configs/train_sft.yaml 로드
2. Unsloth FastLanguageModel 로드 (4-bit)
3. LoRA 어댑터 설정
4. SFTTrainer로 학습
5. MLflow 자동 로깅 (report_to="mlflow")
6. LoRA 어댑터 저장
7. GPU VRAM/전력 사용량 로깅
8. 학습 완료 후 간단한 추론 테스트 (3개 D&D 질문)

**핵심 코드:**
```python
from unsloth import FastLanguageModel
from trl import SFTTrainer, SFTConfig

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=config["model_name"],
    max_seq_length=config["max_seq_length"],
    load_in_4bit=config["load_in_4bit"],
)
model = FastLanguageModel.get_peft_model(model, r=config["lora_r"], ...)
trainer = SFTTrainer(model=model, train_dataset=..., args=SFTConfig(...))
trainer.train()
model.save_pretrained("models/sft-dnd-lora")
```

---

### Task 5: Model Evaluation

**Files:**
- Create: `scripts/04_evaluate.py`

**기능:**
1. 베이스 모델과 파인튜닝 모델 둘 다 로드
2. 평가 데이터셋(validation split)에서 50개 샘플 추출
3. 두 모델에 동일 질문 → 답변 생성
4. 자동 비교 메트릭:
   - 키워드 매칭율 (정답에 포함된 핵심 키워드)
   - 응답 길이 비교
   - D&D 용어 사용 빈도
5. 비교 결과 테이블 출력
6. 결과를 `outputs/eval_comparison.json` 저장
7. MLflow에 메트릭 로깅

---

### Task 6: GGUF Conversion

**Files:**
- Create: `scripts/05_convert_gguf.py`

**기능:**
1. 파인튜닝된 LoRA 어댑터 로드
2. 베이스 모델과 병합 (merge_and_unload)
3. GGUF 변환 (Q4_K_M, Q8_0 두 가지)
4. `models/gguf/` 디렉토리에 저장
5. 변환 전후 파일 크기 출력
6. Ollama용 Modelfile 자동 생성

**Modelfile 템플릿:**
```
FROM ./dnd-expert-q4_k_m.gguf
PARAMETER temperature 0.7
PARAMETER top_p 0.9
SYSTEM "You are a D&D 3.5 rules expert..."
```

---

### Task 7: Ollama Serving

**Files:**
- Create: `scripts/06_serve_ollama.py`

**기능:**
1. Ollama 설치 확인
2. Modelfile로 커스텀 모델 등록 (`ollama create dnd-expert`)
3. 모델 로드 확인
4. 테스트 질문 5개 자동 실행 (API 호출)
5. 응답 시간, tokens/sec 측정
6. 결과 출력

---

### Task 8: DPO Training (Extension)

**Files:**
- Create: `scripts/07_train_dpo.py`

**기능:**
1. SFT 모델 로드 (LoRA 어댑터)
2. DPO 데이터셋 자동 생성:
   - SFT 모델로 D&D 질문에 대한 응답 2개 생성 (temperature 다르게)
   - 원래 정답을 chosen, 생성된 응답을 rejected로
3. DPOTrainer로 학습
4. 평가 비교 (SFT vs SFT+DPO)

---

### Task 9: Automated Benchmark

**Files:**
- Create: `scripts/08_benchmark.py`

**기능:**
1. 커스텀 D&D 벤치마크 태스크 YAML 생성
2. lm-evaluation-harness로 자동 평가
3. 일반 벤치마크도 실행 (MMLU subset, HellaSwag — Catastrophic Forgetting 측정)
4. 결과 비교 테이블 생성
5. MLflow에 벤치마크 결과 로깅

---

### Task 10: Experiment Scripts

**Files:**
- Create: `experiments/compare_rank.py`
- Create: `experiments/compare_quant.py`
- Create: `experiments/compare_base_model.py`

**compare_rank.py:** rank=8, 16, 32, 64로 각각 학습 → VRAM/시간/eval_loss 비교표
**compare_quant.py:** Q4_K_M, Q5_K_M, Q8_0, FP16 변환 → 파일크기/응답품질/속도 비교
**compare_base_model.py:** Llama 3.2 3B vs Qwen 2.5 3B vs Gemma 2 2B 비교

---

### Task 11: Docker Compose Stack

**Files:**
- Create: `docker-compose.yml`
- Create: `monitoring/prometheus.yml`
- Create: `monitoring/grafana/provisioning/datasources/prometheus.yml`
- Create: `monitoring/grafana/provisioning/dashboards/dashboard.yml`
- Create: `monitoring/grafana/dashboards/llm-monitoring.json`

**서비스:**
- ollama (GPU)
- open-webui (port 3000)
- prometheus (port 9090)
- grafana (port 3001)
- mlflow (port 5000)

---

### Task 12: README

**Files:**
- Create: `README.md`

모든 태스크 완료 후, 프로젝트 설명/빠른 시작/아키텍처 다이어그램 포함 README 작성.
