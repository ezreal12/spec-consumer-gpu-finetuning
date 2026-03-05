# 상세 구현 명세: 가정용 GPU 소형 LLM 도메인 특화 파인튜닝

**작성일:** 2026-03-05
**버전:** 2.0 (plan.md v1.0 기반 확장)
**분류:** 상세 구현 명세서
**리서치 기반:** `research/01~06` 조사 결과 종합

---

## 변경 이력

| 버전 | 날짜 | 변경 사항 |
|------|------|----------|
| 1.0 | 2026-03-04 | 초기 프로젝트 계획 (`plan.md`) |
| 2.0 | 2026-03-05 | 상세 구현 명세 확장: 구체적 데이터셋 선정, 프레임워크 비교 결과 반영, MLOps/LLMOps 인프라 추가, 평가 파이프라인 추가, 프로덕션 서빙/모니터링 추가, 자동화 파이프라인 추가 |

---

## 목차

1. [프로젝트 개요 및 목표](#1-프로젝트-개요-및-목표)
2. [시연용 도메인 및 데이터셋 선정](#2-시연용-도메인-및-데이터셋-선정)
3. [프레임워크 선택 및 환경 구성](#3-프레임워크-선택-및-환경-구성)
4. [데이터 파이프라인](#4-데이터-파이프라인)
5. [파인튜닝 구현](#5-파인튜닝-구현)
6. [평가 파이프라인](#6-평가-파이프라인)
7. [모델 변환 및 배포](#7-모델-변환-및-배포)
8. [MLOps/LLMOps 인프라](#8-mlopsllmops-인프라)
9. [프로덕션 서빙 및 모니터링](#9-프로덕션-서빙-및-모니터링)
10. [자동화 파이프라인](#10-자동화-파이프라인)
11. [프로젝트 디렉토리 구조](#11-프로젝트-디렉토리-구조)
12. [예상 결과 및 성공 기준](#12-예상-결과-및-성공-기준)
13. [참고 자료](#13-참고-자료)

---

## 1. 프로젝트 개요 및 목표

### 1.1 목적

가정용 소비자 GPU(RTX 3060~4090)를 활용하여 소형 LLM(7B~13B)을 특정 도메인에 특화 파인튜닝하고, **엔드투엔드 LLMOps 파이프라인**을 구축하여 독립적이고 비용 효율적인 도메인 전문 AI를 완성한다.

### 1.2 plan.md 대비 추가된 범위

`plan.md`에서는 파인튜닝 기법과 하드웨어 사양에 집중했으나, 본 명세에서는 다음 LLMOps 역량을 추가한다:

| 영역 | plan.md 상태 | 본 명세 추가 내용 |
|------|-------------|-----------------|
| **오픈 데이터셋** | 도메인별 최소 데이터량만 명시 | 구체적 HuggingFace 데이터셋 경로, 크기, 라이선스 선정 |
| **프레임워크 선택** | Unsloth 단일 권장 | Unsloth vs Axolotl vs LLaMA-Factory 비교 후 최종 선택 |
| **실험 추적** | 미포함 | MLflow/W&B/TensorBoard 통합 |
| **데이터 버전 관리** | 미포함 | DVC + Git 기반 데이터 관리 |
| **모델 레지스트리** | 미포함 | MLflow Registry + HuggingFace Hub |
| **자동 평가** | 수동 테스트 코드만 제시 | lm-evaluation-harness 기반 자동 벤치마크 파이프라인 |
| **프로덕션 서빙** | Ollama 기본 배포만 | vLLM 프로덕션 서빙 + Ollama 개발용 이중 구성 |
| **모니터링** | 미포함 | Prometheus + Grafana 대시보드, 품질 감시 |
| **CI/CD** | 미포함 | Makefile 기반 자동화 + GitHub Actions 선택 |
| **비용 추적** | 단순 비교표만 제시 | GPU 전력 자동 추적, 훈련 시간 예측 |
| **재현성** | 미포함 | 시드 관리, Docker 환경, pip-compile |

### 1.3 프로젝트 완료 시 확인 가능한 결과물

| 결과물 | 형태 | 확인 방법 |
|--------|------|----------|
| 파인튜닝된 LoRA 어댑터 | `models/adapters/` | 파일 크기 수십~수백 MB |
| GGUF 양자화 모델 | `models/gguf/*.gguf` | Ollama에서 `ollama run` |
| 벤치마크 비교 리포트 | `outputs/reports/comparison.json` | 파인튜닝 전/후 정확도 비교 |
| 레이더 차트 시각화 | `outputs/reports/radar.png` | 도메인 성능 향상 시각 확인 |
| 웹 채팅 인터페이스 | Open-WebUI (http://localhost:3000) | 브라우저에서 대화 테스트 |
| 모니터링 대시보드 | Grafana (http://localhost:3001) | GPU/추론 메트릭 실시간 확인 |
| 실험 추적 UI | MLflow (http://localhost:5000) 또는 W&B 대시보드 | 실험 비교, 하이퍼파라미터 기록 |

---

## 2. 시연용 도메인 및 데이터셋 선정

### 2.1 시연 도메인 선정: 의료 Q&A + 한국어 범용

프로젝트 결과를 가장 뚜렷하게 확인하기 위해 **두 가지 도메인**으로 시연한다:

**1차 시연 — 의료 Q&A (영어)**
- 이유: 파인튜닝 전/후 정확도 차이가 극적 (ICD 정확도 0.01% → 98.83% 사례)
- 벤치마크 풍부 (MedQA, PubMedQA, MedMCQA)
- 할루시네이션 감소 효과 측정 가능

**2차 시연 — 한국어 범용 (한국어)**
- 이유: 한국어 능력 향상이 직관적으로 확인 가능
- KoAlpaca 등 한국어 데이터셋 활용
- Ko-MMLU, Open Ko-LLM Leaderboard로 평가

### 2.2 선정된 데이터셋 (즉시 사용 가능)

#### 의료 도메인 SFT 데이터셋

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 용도 |
|---------|-----------------|------|------|---------|------|
| **AlpaCare-MedInstruct-52k** | `lavita/AlpaCare-MedInstruct-52k` | 52K | Alpaca | Apache 2.0 | **1순위 — 의료 SFT 메인** |
| Medical Meadow WikiDoc | `medalpaca/medical_meadow_wikidoc` | 67K | Q&A | GPL-3.0 | 보충 데이터 |
| PubMedQA | `qiaojin/PubMedQA` | 212K | Q&A | MIT | 평가용 + 추가 학습 |
| MedQuAD | `mlabonne/MedQuad-MedicalQnADataset` | 47K | Q&A | 공개 | 보충 데이터 |

**선정 이유**: AlpaCare-MedInstruct-52k는 GPT-4로 생성된 고품질 의료 instruction 데이터로, Alpaca 형식이라 즉시 SFT에 사용 가능. 52K는 가정용 GPU에서 1~3시간 내 훈련 완료 가능한 적정 크기.

#### 한국어 범용 SFT 데이터셋

| 데이터셋 | HuggingFace 경로 | 크기 | 형식 | 라이선스 | 용도 |
|---------|-----------------|------|------|---------|------|
| **KoAlpaca v1.1a** | `beomi/KoAlpaca-v1.1a` | 21K | Alpaca | CC BY-SA 4.0 | **1순위 — 빠른 시작** |
| KULLM v2 | `nlpai-lab/kullm-v2` | 153K | 싱글턴 | 공개 | 확장 학습 |
| KIT-19 | 서울대학교 | 95K | Instruction | 공개 | 한국어 NLP 특화 |

#### DPO 선호도 데이터셋 (SFT 이후 정렬용)

| 데이터셋 | HuggingFace 경로 | 크기 | 라이선스 | 용도 |
|---------|-----------------|------|---------|------|
| **UltraFeedback Cleaned** | `argilla/ultrafeedback-binarized-preferences-cleaned` | 61K | MIT | **영어 DPO 표준** |
| ko_Ultrafeedback | `maywell/ko_Ultrafeedback_binarized` | - | 공개 | 한국어 DPO |
| Orca DPO Pairs | `HuggingFaceH4/orca_dpo_pairs` | 13K | MIT | 경량 DPO |

#### 평가용 벤치마크 데이터셋

| 벤치마크 | HuggingFace 경로 | 평가 대상 |
|---------|-----------------|----------|
| MedQA | lm-eval 내장 | 의료 도메인 정확도 |
| MMLU | lm-eval 내장 | 범용 지식 (catastrophic forgetting 감시) |
| HellaSwag | lm-eval 내장 | 상식 추론 |
| KMMLU | lm-eval 내장 | 한국어 지식 |
| GSM8K | lm-eval 내장 | 수학 추론 |

### 2.3 베이스 모델 선정

| 시연 | 베이스 모델 | 크기 | 라이선스 | 선정 이유 |
|------|-----------|------|---------|----------|
| 의료 Q&A | `unsloth/Llama-3.1-8B-Instruct` | 8B | Meta Llama 3 | 의료 파인튜닝 성공 사례 최다, 사실 기반 응답 강점 |
| 한국어 범용 | `unsloth/Llama-3.1-8B-Instruct` | 8B | Meta Llama 3 | 동일 모델로 도메인 차이만 비교 가능 |
| (대안) | `unsloth/Qwen3-8B` | 8B | Apache 2.0 | 상업 자유, 다국어 강점 |

---

## 3. 프레임워크 선택 및 환경 구성

### 3.1 파인튜닝 프레임워크 최종 선택: Unsloth

리서치 결과 (`research/02-finetuning-frameworks.md`) 비교 후 **Unsloth**를 메인 프레임워크로 선정한다.

**선정 근거:**

| 기준 | Unsloth | Axolotl | LLaMA-Factory |
|------|---------|---------|---------------|
| 단일 GPU 성능 | **2-5x 빠름** | 보통 | 좋음 |
| VRAM 효율 | **70-80% 절감** | 좋음 | 좋음 |
| 8GB GPU 호환 | **최적** | 가능 | 가능 |
| GGUF 변환 내장 | **Dynamic 2.0** | 외부 도구 | 내장 |
| 사용 난이도 | 쉬움 | 중간 (YAML) | 매우 쉬움 |
| GRPO/DPO 지원 | **90% VRAM 절감** | 지원 | 지원 |

**결론**: 가정용 GPU 환경(8~24GB VRAM)에서의 단일 GPU 성능과 VRAM 효율이 가장 중요한 요소이므로, Unsloth가 최적.

**보조 프레임워크**: Axolotl (YAML 기반 설정 관리가 필요한 반복 실험 시)

### 3.2 소프트웨어 스택 확정

| 레이어 | 도구 | 버전 | 용도 |
|--------|------|------|------|
| **OS** | Ubuntu 22.04 LTS | - | 호스트 OS |
| **드라이버** | NVIDIA Driver | 550+ | GPU 드라이버 |
| **CUDA** | CUDA Toolkit | 12.1 | GPU 컴퓨팅 |
| **Python** | Python | 3.11 | 런타임 |
| **프레임워크** | Unsloth | 최신 | 파인튜닝 엔진 |
| **훈련** | TRL + PEFT | 0.12+ / 0.13+ | SFT/DPO Trainer |
| **양자화** | bitsandbytes | 0.44+ | QLoRA 4bit |
| **데이터** | datasets | 3.x | 데이터 로딩 |
| **평가** | lm-evaluation-harness | 0.4.9+ | 자동 벤치마크 |
| **실험 추적** | MLflow + TensorBoard | 3.x / 최신 | 실험 관리 |
| **데이터 관리** | DVC | 최신 | 데이터 버전 관리 |
| **서빙 (개발)** | Ollama | 최신 | 로컬 테스트 |
| **서빙 (프로덕션)** | vLLM | 최신 | 고성능 서빙 |
| **웹 UI** | Open-WebUI | 최신 | 채팅 인터페이스 |
| **모니터링** | Prometheus + Grafana | 최신 | 메트릭 대시보드 |
| **하이퍼파라미터** | Optuna | 4.5+ | 자동 탐색 |

### 3.3 환경 설치 명령

```bash
# 1. Conda 환경 생성
conda create -n finetuning python=3.11 -y
conda activate finetuning

# 2. PyTorch + CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. Unsloth (RTX 30xx/40xx Ampere+)
pip install unsloth[cu121-ampere]

# 4. 핵심 라이브러리
pip install transformers accelerate datasets trl peft bitsandbytes einops

# 5. 평가 프레임워크
pip install lm-eval

# 6. MLOps 도구
pip install mlflow tensorboard optuna

# 7. 데이터 버전 관리
pip install dvc

# 8. 서빙 (vLLM은 별도 환경 권장)
pip install llama-cpp-python

# 9. 시각화/유틸리티
pip install matplotlib seaborn scikit-learn

# 10. 환경 고정
pip-compile requirements.in -o requirements.txt
```

### 3.4 환경 검증 스크립트

```python
#!/usr/bin/env python3
"""환경 설치 검증 스크립트: scripts/verify_env.py"""

import sys

def check_gpu():
    import torch
    assert torch.cuda.is_available(), "CUDA 사용 불가"
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB)")
    return vram_gb

def check_unsloth():
    import unsloth
    print(f"Unsloth: {unsloth.__version__}")

def check_lm_eval():
    import lm_eval
    print(f"lm-eval: {lm_eval.__version__}")

def check_mlflow():
    import mlflow
    print(f"MLflow: {mlflow.__version__}")

if __name__ == "__main__":
    vram = check_gpu()
    check_unsloth()
    check_lm_eval()
    check_mlflow()

    if vram >= 24:
        print("등급: 24GB — 모든 소형 LLM 파인튜닝 가능")
    elif vram >= 12:
        print("등급: 12GB — 7B~13B QLoRA 가능")
    elif vram >= 8:
        print("등급: 8GB — 7B QLoRA 가능 (제한적)")
    else:
        print("경고: VRAM 부족 — 파인튜닝 불가")
        sys.exit(1)
```

---

## 4. 데이터 파이프라인

### 4.1 파이프라인 흐름

```
[HuggingFace Hub]     [로컬 데이터]
       |                    |
       v                    v
  [1. 데이터 수집/로딩]
       |
       v
  [2. 포맷 변환 (→ ChatML/Alpaca)]
       |
       v
  [3. 품질 검증 (중복 제거, 유해 필터)]
       |
       v
  [4. 토큰 길이 분석]
       |
       v
  [5. Train/Val/Test 분할 (80/10/10)]
       |
       v
  [6. DVC 버전 태깅]
       |
       v
  [data/splits/train.jsonl, val.jsonl, test.jsonl]
```

### 4.2 데이터 수집 및 로딩

```python
"""scripts/data/prepare.py — 데이터 수집 및 전처리"""

from datasets import load_dataset
from unsloth.chat_templates import get_chat_template, standardize_sharegpt

def load_medical_dataset():
    """의료 도메인 데이터셋 로딩"""
    dataset = load_dataset("lavita/AlpaCare-MedInstruct-52k", split="train")
    return dataset

def load_korean_dataset():
    """한국어 범용 데이터셋 로딩"""
    dataset = load_dataset("beomi/KoAlpaca-v1.1a", split="train")
    return dataset

def convert_alpaca_to_chatml(dataset):
    """Alpaca 형식 → ChatML messages 형식 변환"""
    def transform(example):
        user_content = example["instruction"]
        if example.get("input"):
            user_content += f"\n{example['input']}"
        return {
            "messages": [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": example["output"]}
            ]
        }
    return dataset.map(transform, remove_columns=dataset.column_names)
```

### 4.3 데이터 품질 검증 자동화

```python
"""scripts/data/validate.py — 데이터 품질 자동 검증"""

import hashlib
from collections import Counter

class DataValidator:
    def __init__(self, dataset):
        self.dataset = dataset
        self.report = {}

    def check_duplicates(self):
        """중복 데이터 감지"""
        hashes = set()
        duplicates = 0
        for item in self.dataset:
            h = hashlib.md5(str(item).encode()).hexdigest()
            if h in hashes:
                duplicates += 1
            hashes.add(h)
        self.report["duplicates"] = duplicates
        self.report["duplicate_rate"] = duplicates / len(self.dataset)
        return duplicates

    def check_format_consistency(self):
        """포맷 일관성 확인"""
        errors = 0
        for i, item in enumerate(self.dataset):
            if "messages" not in item:
                errors += 1
            elif len(item["messages"]) < 2:
                errors += 1
        self.report["format_errors"] = errors
        return errors

    def check_length_distribution(self, tokenizer, max_length=2048):
        """토큰 길이 분포 분석"""
        lengths = []
        over_limit = 0
        for item in self.dataset:
            text = str(item)
            tokens = len(tokenizer.encode(text))
            lengths.append(tokens)
            if tokens > max_length:
                over_limit += 1

        import numpy as np
        self.report["token_stats"] = {
            "mean": float(np.mean(lengths)),
            "median": float(np.median(lengths)),
            "p95": float(np.percentile(lengths, 95)),
            "p99": float(np.percentile(lengths, 99)),
            "max": int(np.max(lengths)),
            "over_limit": over_limit,
            "over_limit_rate": over_limit / len(lengths)
        }
        return self.report["token_stats"]

    def generate_report(self):
        """검증 리포트 생성"""
        self.report["total_samples"] = len(self.dataset)
        self.report["passed"] = (
            self.report.get("duplicate_rate", 1) < 0.05 and
            self.report.get("format_errors", 1) == 0 and
            self.report.get("token_stats", {}).get("over_limit_rate", 1) < 0.10
        )
        return self.report
```

### 4.4 DVC 데이터 버전 관리

```bash
# 프로젝트 DVC 초기화
cd llm-finetune-project
git init
dvc init

# 데이터 파일 추적
dvc add data/splits/train.jsonl
dvc add data/splits/val.jsonl
dvc add data/splits/test.jsonl

# Git에 메타파일 커밋
git add data/splits/*.dvc data/.gitignore
git commit -m "데이터셋 v1.0: AlpaCare-MedInstruct-52k"

# 로컬 리모트 설정 (외장 HDD)
dvc remote add -d local /mnt/external-hdd/dvc-storage
dvc push
```

**DVC 파이프라인 정의 (`dvc.yaml`):**
```yaml
stages:
  prepare_data:
    cmd: python scripts/data/prepare.py --domain medical
    deps:
      - scripts/data/prepare.py
    outs:
      - data/processed/medical.jsonl

  validate_data:
    cmd: python scripts/data/validate.py --input data/processed/medical.jsonl
    deps:
      - scripts/data/validate.py
      - data/processed/medical.jsonl
    metrics:
      - outputs/data_validation_report.json:
          cache: false

  split_data:
    cmd: python scripts/data/split.py --input data/processed/medical.jsonl
    deps:
      - data/processed/medical.jsonl
    outs:
      - data/splits/train.jsonl
      - data/splits/val.jsonl
      - data/splits/test.jsonl
```

---

## 5. 파인튜닝 구현

### 5.1 SFT 파인튜닝 전체 코드

```python
"""scripts/train/train_sft.py — Unsloth QLoRA SFT 파인튜닝"""

import os
import json
import mlflow
from unsloth import FastLanguageModel
from unsloth.chat_templates import get_chat_template
from trl import SFTTrainer
from transformers import TrainingArguments, EarlyStoppingCallback
from datasets import load_dataset

# ============================================================
# 설정
# ============================================================
CONFIG = {
    "model_name": "unsloth/Llama-3.1-8B-Instruct",
    "max_seq_length": 2048,
    "lora_r": 16,
    "lora_alpha": 16,
    "learning_rate": 2e-4,
    "num_epochs": 3,
    "batch_size": 2,
    "gradient_accumulation": 4,
    "seed": 42,
    "output_dir": "outputs/medical-sft",
    "dataset_path": "data/splits/train.jsonl",
}

# ============================================================
# 1. MLflow 실험 추적 시작
# ============================================================
mlflow.set_tracking_uri("file:///workspace/mlruns")
mlflow.set_experiment("medical-sft")

with mlflow.start_run(run_name=f"lora-r{CONFIG['lora_r']}-lr{CONFIG['learning_rate']}"):
    mlflow.log_params(CONFIG)

    # ============================================================
    # 2. 모델 로드 (4bit 양자화)
    # ============================================================
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=CONFIG["model_name"],
        max_seq_length=CONFIG["max_seq_length"],
        dtype=None,           # 자동 선택 (fp16)
        load_in_4bit=True,    # QLoRA 필수
    )

    # ============================================================
    # 3. LoRA 어댑터 구성
    # ============================================================
    model = FastLanguageModel.get_peft_model(
        model,
        r=CONFIG["lora_r"],
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=CONFIG["lora_alpha"],
        lora_dropout=0,
        bias="none",
        use_gradient_checkpointing="unsloth",  # 30% VRAM 추가 절감
        random_state=CONFIG["seed"],
    )

    # ============================================================
    # 4. 데이터셋 로드 및 포맷팅
    # ============================================================
    tokenizer = get_chat_template(tokenizer, chat_template="llama-3")

    dataset = load_dataset("json", data_files=CONFIG["dataset_path"], split="train")
    val_dataset = load_dataset("json", data_files="data/splits/val.jsonl", split="train")

    def formatting_func(examples):
        texts = [tokenizer.apply_chat_template(
            convo, tokenize=False, add_generation_prompt=False
        ) for convo in examples["messages"]]
        return {"text": texts}

    dataset = dataset.map(formatting_func, batched=True)
    val_dataset = val_dataset.map(formatting_func, batched=True)

    # ============================================================
    # 5. 훈련 실행
    # ============================================================
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        eval_dataset=val_dataset,
        dataset_text_field="text",
        max_seq_length=CONFIG["max_seq_length"],
        dataset_num_proc=2,
        args=TrainingArguments(
            per_device_train_batch_size=CONFIG["batch_size"],
            gradient_accumulation_steps=CONFIG["gradient_accumulation"],
            warmup_steps=5,
            num_train_epochs=CONFIG["num_epochs"],
            learning_rate=CONFIG["learning_rate"],
            fp16=True,
            bf16=False,
            logging_steps=10,
            optim="paged_adamw_8bit",
            weight_decay=0.01,
            lr_scheduler_type="cosine",
            seed=CONFIG["seed"],
            output_dir=CONFIG["output_dir"],
            save_strategy="steps",
            save_steps=200,
            save_total_limit=3,
            eval_strategy="steps",
            eval_steps=200,
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            report_to="tensorboard",
        ),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    stats = trainer.train()

    # ============================================================
    # 6. 결과 로깅
    # ============================================================
    mlflow.log_metrics({
        "train_loss": stats.metrics["train_loss"],
        "train_runtime": stats.metrics["train_runtime"],
        "train_samples_per_second": stats.metrics["train_samples_per_second"],
    })

    # ============================================================
    # 7. 모델 저장
    # ============================================================
    # LoRA 어댑터 저장
    model.save_pretrained("models/adapters/medical-lora")
    tokenizer.save_pretrained("models/adapters/medical-lora")
    mlflow.log_artifacts("models/adapters/medical-lora", artifact_path="lora_adapter")

    # 병합 모델 저장 (배포용)
    model.save_pretrained_merged("models/merged/medical-merged", tokenizer,
                                  save_method="merged_16bit")

    # GGUF 변환
    model.save_pretrained_gguf("models/gguf/medical", tokenizer,
                                quantization_method="q4_k_m")

    print("훈련 완료!")
```

### 5.2 DPO 선호도 정렬 (SFT 이후)

```python
"""scripts/train/train_dpo.py — DPO 선호도 정렬"""

from unsloth import FastLanguageModel, PatchDPOTrainer
PatchDPOTrainer()

from trl import DPOTrainer
from transformers import TrainingArguments
from datasets import load_dataset

# SFT 모델 로드 (LoRA 어댑터 포함)
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="models/adapters/medical-lora",
    max_seq_length=2048,
    load_in_4bit=True,
)

# DPO 데이터셋 로드
dpo_dataset = load_dataset(
    "argilla/ultrafeedback-binarized-preferences-cleaned",
    split="train"
)

# DPO 훈련
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=None,  # LoRA 사용 시 None
    args=TrainingArguments(
        per_device_train_batch_size=2,
        gradient_accumulation_steps=4,
        learning_rate=5e-5,  # DPO는 낮은 학습률
        num_train_epochs=1,
        fp16=True,
        optim="paged_adamw_8bit",
        output_dir="outputs/medical-dpo",
        logging_steps=10,
        seed=42,
    ),
    train_dataset=dpo_dataset,
    tokenizer=tokenizer,
    max_length=1024,
    max_prompt_length=512,
)

dpo_trainer.train()
```

### 5.3 하이퍼파라미터 자동 탐색

```python
"""scripts/train/sweep.py — Optuna 하이퍼파라미터 탐색"""

import optuna

def objective(trial):
    lr = trial.suggest_float("learning_rate", 1e-5, 5e-4, log=True)
    lora_r = trial.suggest_categorical("lora_r", [8, 16, 32])
    lora_alpha = trial.suggest_categorical("lora_alpha", [16, 32])
    batch_size = trial.suggest_categorical("batch_size", [1, 2, 4])

    # 훈련 실행 (짧은 에포크로 빠른 탐색)
    val_loss = run_short_training(
        lr=lr, lora_r=lora_r, lora_alpha=lora_alpha,
        batch_size=batch_size, max_steps=200
    )
    return val_loss

study = optuna.create_study(
    direction="minimize",
    study_name="medical-sft-sweep",
    storage="sqlite:///outputs/optuna.db"
)
study.optimize(objective, n_trials=10)

print(f"최적 파라미터: {study.best_params}")
print(f"최적 val_loss: {study.best_value:.4f}")
```

### 5.4 GPU 등급별 훈련 설정 매트릭스

| 설정 | 8GB GPU | 12GB GPU | 16GB GPU | 24GB GPU |
|------|---------|----------|----------|----------|
| `load_in_4bit` | True | True | True | True/False |
| `max_seq_length` | 2048 | 4096 | 4096~8192 | 8192+ |
| `batch_size` | 1~2 | 2~4 | 4 | 4~8 |
| `gradient_accumulation` | 4~8 | 4 | 4 | 4 |
| `fp16` / `bf16` | fp16 필수 | fp16 또는 bf16 | bf16 가능 | bf16 권장 |
| `optim` | paged_adamw_8bit | paged_adamw_8bit | adamw_bnb_8bit | adamw_torch |
| `gradient_checkpointing` | "unsloth" 필수 | "unsloth" 권장 | "unsloth" 선택 | 선택 |

---

## 6. 평가 파이프라인

### 6.1 자동 벤치마크 평가

```bash
#!/bin/bash
# scripts/eval/run_benchmarks.sh — 자동 벤치마크 실행

BASE_MODEL="meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH="models/adapters/medical-lora"
TASKS="mmlu,hellaswag,arc_challenge,truthfulqa_mc2"
DOMAIN_TASKS="medqa_4options,pubmedqa"  # 의료 도메인

# 1. 베이스 모델 평가
echo "=== 베이스 모델 평가 ==="
lm-eval --model hf \
  --model_args pretrained=$BASE_MODEL \
  --tasks $TASKS,$DOMAIN_TASKS \
  --batch_size auto \
  --output_path outputs/eval_results/base/

# 2. 파인튜닝 모델 평가
echo "=== 파인튜닝 모델 평가 ==="
lm-eval --model hf \
  --model_args pretrained=$BASE_MODEL,peft=$ADAPTER_PATH \
  --tasks $TASKS,$DOMAIN_TASKS \
  --batch_size auto \
  --output_path outputs/eval_results/finetuned/

# 3. 비교 리포트 생성
python scripts/eval/compare.py \
  --base outputs/eval_results/base/ \
  --finetuned outputs/eval_results/finetuned/ \
  --output outputs/reports/
```

### 6.2 자동 비교 및 시각화

```python
"""scripts/eval/compare.py — 파인튜닝 전/후 자동 비교"""

import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def load_results(result_dir):
    """lm-eval 결과 JSON 파싱"""
    results = {}
    for f in Path(result_dir).rglob("results_*.json"):
        with open(f) as fp:
            data = json.load(fp)
            for task, metrics in data.get("results", {}).items():
                for key, val in metrics.items():
                    if key.endswith(",none") and isinstance(val, (int, float)):
                        metric_name = key.replace(",none", "")
                        results[f"{task}/{metric_name}"] = val
    return results

def create_comparison_report(base_dir, ft_dir, output_dir):
    base = load_results(base_dir)
    ft = load_results(ft_dir)

    report = {"comparisons": []}
    tasks, base_scores, ft_scores = [], [], []

    for key in sorted(set(base.keys()) & set(ft.keys())):
        b, f = base[key] * 100, ft[key] * 100
        delta = f - b
        report["comparisons"].append({
            "task": key, "base": round(b, 2),
            "finetuned": round(f, 2), "delta": round(delta, 2)
        })
        tasks.append(key.split("/")[0])
        base_scores.append(b)
        ft_scores.append(f)

    # 레이더 차트 생성
    unique_tasks = list(dict.fromkeys(tasks))
    b_avg = [np.mean([base_scores[i] for i, t in enumerate(tasks) if t == ut]) for ut in unique_tasks]
    f_avg = [np.mean([ft_scores[i] for i, t in enumerate(tasks) if t == ut]) for ut in unique_tasks]

    create_radar_chart(b_avg, f_avg, unique_tasks, f"{output_dir}/radar.png")
    create_bar_chart(b_avg, f_avg, unique_tasks, f"{output_dir}/bar.png")

    # JSON 리포트 저장
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    with open(f"{output_dir}/comparison.json", "w") as fp:
        json.dump(report, fp, indent=2, ensure_ascii=False)

    return report

def create_radar_chart(base, ft, labels, path):
    N = len(labels)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    base += base[:1]
    ft += ft[:1]

    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    ax.plot(angles, base, 'o-', linewidth=2, label='Base Model', color='#2196F3')
    ax.fill(angles, base, alpha=0.15, color='#2196F3')
    ax.plot(angles, ft, 'o-', linewidth=2, label='Fine-tuned', color='#FF5722')
    ax.fill(angles, ft, alpha=0.15, color='#FF5722')
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, size=9)
    ax.set_ylim(0, 100)
    ax.legend(loc='upper right')
    ax.set_title('Base vs Fine-tuned Performance', size=14, pad=20)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')

def create_bar_chart(base, ft, labels, path):
    x = np.arange(len(labels))
    width = 0.35
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.bar(x - width/2, base, width, label='Base', color='#2196F3')
    ax.bar(x + width/2, ft, width, label='Fine-tuned', color='#FF5722')
    for i, (b, f) in enumerate(zip(base, ft)):
        delta = f - b
        color = 'green' if delta > 0 else 'red'
        ax.annotate(f'{delta:+.1f}', xy=(x[i]+width/2, f), ha='center', va='bottom',
                   color=color, fontweight='bold')
    ax.set_ylabel('Score (%)')
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha='right')
    ax.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=150)
```

### 6.3 LLM-as-a-Judge 평가

```python
"""scripts/eval/llm_judge.py — GPT-4 기반 응답 품질 평가"""

EVALUATION_PROMPT = """
Please act as an impartial judge and evaluate the quality
of the response provided by an AI assistant to the user question.

Consider: Helpfulness, Relevance, Accuracy, Depth, Clarity.

[Question]
{question}

[Response]
{response}

Rate the response on a scale of 1-10.
Provide your explanation first, then: Rating: [[score]]
"""

PAIRWISE_PROMPT = """
Compare two AI assistant responses. Choose the better one.

[Question]
{question}

[Assistant A]
{response_a}

[Assistant B]
{response_b}

Output: "[[A]]" if A is better, "[[B]]" if B is better, "[[C]]" for tie.
"""

def evaluate_with_judge(questions, base_responses, ft_responses, judge_model="gpt-4o"):
    """파인튜닝 전/후 응답을 GPT-4로 블라인드 비교"""
    import random
    results = {"a_wins": 0, "b_wins": 0, "ties": 0}

    for q, base_r, ft_r in zip(questions, base_responses, ft_responses):
        # 순서 무작위화 (위치 바이어스 방지)
        if random.random() > 0.5:
            a, b = base_r, ft_r
            mapping = {"A": "base", "B": "finetuned"}
        else:
            a, b = ft_r, base_r
            mapping = {"A": "finetuned", "B": "base"}

        # GPT-4 Judge 호출
        verdict = call_judge(PAIRWISE_PROMPT.format(
            question=q, response_a=a, response_b=b
        ), model=judge_model)

        if "[[A]]" in verdict:
            results[f"{mapping['A']}_wins"] = results.get(f"{mapping['A']}_wins", 0) + 1
        elif "[[B]]" in verdict:
            results[f"{mapping['B']}_wins"] = results.get(f"{mapping['B']}_wins", 0) + 1
        else:
            results["ties"] += 1

    return results
```

### 6.4 도메인별 벤치마크 매핑

| 도메인 | lm-eval 태스크 | 추가 평가 |
|--------|---------------|----------|
| 의료 | `medqa_4options`, `pubmedqa` | LLM-as-Judge (임상 정확성) |
| 한국어 | `kmmlu`, `ko_arc`, `ko_hellaswag` | 한국어 응답 유창성 평가 |
| 범용 (forgetting 감시) | `mmlu`, `hellaswag`, `arc_challenge` | 성능 유지 확인 |
| 코딩 | `humaneval`, `mbpp` | pass@k |
| 수학 | `gsm8k`, `math` | exact match |

---

## 7. 모델 변환 및 배포

### 7.1 모델 변환 파이프라인

```
[LoRA 어댑터] → [병합 (merge)] → [GGUF 변환] → [양자화]
                                      |
                            ┌─────────┼─────────┐
                            v         v         v
                         q4_k_m    q5_k_m    q8_0
                            |
                            v
                    [Ollama 등록] → [서빙 시작]
```

### 7.2 GGUF 변환 스크립트

```bash
#!/bin/bash
# scripts/deploy/convert_gguf.sh

MODEL_DIR="models/merged/medical-merged"
OUTPUT_DIR="models/gguf"
mkdir -p $OUTPUT_DIR

echo "=== GGUF 변환 시작 ==="

# Unsloth 내장 변환 (Python 스크립트에서 이미 수행)
# 수동 변환이 필요한 경우 llama.cpp 사용:

# 1. HF → GGUF FP16 변환
python tools/llama.cpp/convert_hf_to_gguf.py \
    $MODEL_DIR \
    --outfile $OUTPUT_DIR/model-f16.gguf \
    --outtype f16

# 2. 양자화 (복수 형식)
for QUANT in Q4_K_M Q5_K_M Q8_0; do
    tools/llama.cpp/build/bin/llama-quantize \
        $OUTPUT_DIR/model-f16.gguf \
        $OUTPUT_DIR/model-${QUANT}.gguf \
        $QUANT
    echo "  $QUANT: $(du -h $OUTPUT_DIR/model-${QUANT}.gguf | cut -f1)"
done

echo "=== 변환 완료 ==="
```

### 7.3 Ollama 자동 등록 및 배포

```bash
#!/bin/bash
# scripts/deploy/register_ollama.sh

MODEL_NAME="medical-llm"
VERSION="v1.0"
GGUF_PATH="./models/gguf/model-Q4_K_M.gguf"

# Modelfile 생성
cat > Modelfile << 'EOF'
FROM ./models/gguf/model-Q4_K_M.gguf
SYSTEM "You are a medical AI assistant. Provide accurate, evidence-based medical information. Always recommend consulting a healthcare professional for specific medical concerns."
PARAMETER temperature 0.1
PARAMETER top_p 0.9
PARAMETER num_ctx 4096
EOF

# Ollama 등록
ollama create ${MODEL_NAME}:${VERSION} -f Modelfile

# 테스트
echo "=== 모델 테스트 ==="
ollama run ${MODEL_NAME}:${VERSION} "What are the common symptoms of hypertension?"

echo "=== 배포 완료: ${MODEL_NAME}:${VERSION} ==="
```

### 7.4 GGUF 양자화 형식 비교

| 형식 | 비트 | 7B 파일 크기 | 품질 | 추론 속도 | 권장 |
|------|------|-------------|------|----------|------|
| q4_k_m | ~4.8 | ~4.1 GB | 양호 | 빠름 | **기본 권장** |
| q5_k_m | ~5.7 | ~5.3 GB | 좋음 | 보통 | 품질 우선 |
| q8_0 | ~8.5 | ~7.7 GB | 거의 무손실 | 느림 | VRAM 여유 시 |
| f16 | 16 | ~14 GB | 무손실 | 가장 느림 | 참조용 |

---

## 8. MLOps/LLMOps 인프라

### 8.1 실험 추적 (MLflow)

```python
"""src/tracking/mlflow_setup.py — MLflow 실험 추적 통합"""

import mlflow

def setup_mlflow(experiment_name="llm-finetuning"):
    """MLflow 로컬 서버 설정"""
    mlflow.set_tracking_uri("file:///workspace/mlruns")
    mlflow.set_experiment(experiment_name)

def log_training_run(config, metrics, adapter_path):
    """훈련 결과 기록"""
    with mlflow.start_run():
        mlflow.log_params(config)
        mlflow.log_metrics(metrics)
        mlflow.log_artifacts(adapter_path, artifact_path="lora_adapter")

def register_model(run_id, model_name, alias="dev"):
    """모델 레지스트리 등록"""
    client = mlflow.MlflowClient()
    model_uri = f"runs:/{run_id}/lora_adapter"
    mv = mlflow.register_model(model_uri, model_name)
    client.set_registered_model_alias(model_name, alias, mv.version)
```

**MLflow 로컬 서버 시작:**
```bash
mlflow server \
  --backend-store-uri sqlite:///mlruns.db \
  --default-artifact-root ./mlruns \
  --host 0.0.0.0 --port 5000
```

### 8.2 모델 레지스트리 워크플로우

```
[훈련 완료] → MLflow 자동 등록 (@dev)
     |
     v
[벤치마크 통과] → 수동 승격 (@staging)
     |
     v
[프로덕션 배포] → 수동 승격 (@champion)
```

```python
# 모델 승격 예시
client = mlflow.MlflowClient()

# staging으로 승격
client.set_registered_model_alias("medical-llm", "staging", version=2)

# champion으로 승격 (프로덕션)
client.set_registered_model_alias("medical-llm", "champion", version=2)

# champion 모델 로드
model = mlflow.pyfunc.load_model("models:/medical-llm@champion")
```

### 8.3 모델 아티팩트 관리 구조

```
models/
├── adapters/                # LoRA 어댑터 (수십~수백 MB)
│   ├── medical-lora/
│   │   ├── adapter_config.json
│   │   └── adapter_model.safetensors
│   └── korean-lora/
├── merged/                  # 병합 모델 (수~십수 GB)
│   └── medical-merged/
│       ├── config.json
│       ├── tokenizer.json
│       └── model-*.safetensors
└── gguf/                    # GGUF 양자화 (수 GB)
    ├── medical-Q4_K_M.gguf
    ├── medical-Q5_K_M.gguf
    └── medical-Q8_0.gguf
```

### 8.4 재현성 보장

**환경 고정:**
```bash
# requirements.in (직접 의존성)
torch>=2.4.0
transformers>=4.45.0
peft>=0.13.0
trl>=0.12.0
bitsandbytes>=0.44.0
unsloth[cu121-ampere]
lm-eval>=0.4.9
mlflow>=3.0.0
dvc>=3.0.0
optuna>=4.5.0

# 잠금 파일 생성
pip-compile requirements.in -o requirements.txt
```

**Docker 환경:**
```dockerfile
FROM nvidia/cuda:12.1-devel-ubuntu22.04

RUN apt-get update && apt-get install -y python3.11 python3-pip git wget
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

WORKDIR /workspace
COPY . .
ENV PYTHONPATH=/workspace/src
```

**시드 관리:**
```python
def set_seed(seed=42):
    import random, numpy as np, torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
```

---

## 9. 프로덕션 서빙 및 모니터링

### 9.1 서빙 이중 구성

| 환경 | 프레임워크 | 용도 | 특징 |
|------|-----------|------|------|
| 개발/테스트 | **Ollama** | 빠른 프롬프트 테스트, 단일 사용자 | 설치 간편, GGUF 전용 |
| 프로덕션 | **vLLM** | 다중 사용자, 고동시성 | 16.6x 빠른 throughput |

### 9.2 Docker Compose 전체 서빙 스택

```yaml
# docker-compose.yml — 전체 서빙 + 모니터링 스택
version: "3.8"

services:
  # === 모델 서빙 ===
  vllm:
    image: vllm/vllm-openai:latest
    command: >
      --model /models/merged/medical-merged
      --max-model-len 4096
      --gpu-memory-utilization 0.9
    ports:
      - "8000:8000"
    volumes:
      - ./models:/models
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
    restart: unless-stopped

  # === 웹 UI ===
  open-webui:
    image: ghcr.io/open-webui/open-webui:latest
    ports:
      - "3000:8080"
    environment:
      - OPENAI_API_BASE_URL=http://vllm:8000/v1
      - OPENAI_API_KEY=not-needed
    volumes:
      - webui_data:/app/backend/data
    depends_on:
      vllm:
        condition: service_healthy
    restart: unless-stopped

  # === 모니터링 ===
  prometheus:
    image: prom/prometheus:latest
    ports:
      - "9090:9090"
    volumes:
      - ./configs/prometheus.yml:/etc/prometheus/prometheus.yml
      - prometheus_data:/prometheus
    restart: unless-stopped

  grafana:
    image: grafana/grafana:latest
    ports:
      - "3001:3000"
    environment:
      - GF_SECURITY_ADMIN_PASSWORD=admin
    volumes:
      - grafana_data:/var/lib/grafana
    depends_on:
      - prometheus
    restart: unless-stopped

  dcgm-exporter:
    image: nvcr.io/nvidia/k8s/dcgm-exporter:latest
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    ports:
      - "9400:9400"
    restart: unless-stopped

volumes:
  webui_data:
  prometheus_data:
  grafana_data:
```

### 9.3 Prometheus 설정

```yaml
# configs/prometheus.yml
scrape_configs:
  - job_name: 'vllm'
    scrape_interval: 15s
    static_configs:
      - targets: ['vllm:8000']

  - job_name: 'nvidia-gpu'
    scrape_interval: 15s
    static_configs:
      - targets: ['dcgm-exporter:9400']
```

### 9.4 핵심 모니터링 메트릭

| 메트릭 | 설명 | 권장 임계값 | 알림 기준 |
|--------|------|-----------|----------|
| TTFT | 첫 토큰 생성 시간 | < 500ms | > 2s |
| TPOT | 토큰당 생성 시간 | < 50ms | > 100ms |
| GPU Utilization | GPU 연산 사용률 | 70-90% | > 95% |
| GPU Memory | VRAM 사용량 | < 90% | > 95% |
| Error Rate | 실패 요청 비율 | < 1% | > 5% |
| KV Cache Usage | KV 캐시 사용률 | < 90% | > 95% |

### 9.5 모델 품질 모니터링

```python
"""scripts/monitoring/quality_check.py — 주기적 품질 검증"""

def weekly_quality_check():
    """골든 데이터셋으로 주간 품질 검증"""
    golden_set = load_golden_dataset("data/golden/medical_golden_50.jsonl")
    model = load_serving_model()

    results = []
    for item in golden_set:
        response = model.generate(item["question"])
        score = evaluate_accuracy(response, item["expected_answer"])
        results.append(score)

    accuracy = sum(results) / len(results)

    if accuracy < 0.80:  # 임계값 이하 시 알림
        send_alert(f"모델 품질 저하 감지: 정확도 {accuracy:.2%}")
        log_quality_issue(accuracy, results)

    return accuracy
```

### 9.6 롤백 전략

```
models/
├── v1.0/  ← 이전 안정 버전 (롤백 대상)
├── v1.1/  ← 현재 프로덕션
└── v1.2/  ← 스테이징 (검증 중)
```

- 자동 롤백 트리거: 에러율 > 5% 또는 골든 데이터셋 정확도 10% 이상 하락
- Ollama에서는 태그 기반 롤백: `ollama run medical-llm:v1.0`

---

## 10. 자동화 파이프라인

### 10.1 Makefile 기반 원커맨드 자동화

```makefile
# Makefile — 전체 파이프라인 자동화

.PHONY: setup data train eval deploy serve monitor all clean

# === 환경 설정 ===
setup:
	pip install -r requirements.txt
	dvc init || true
	python scripts/verify_env.py

# === 데이터 파이프라인 ===
data-prepare:
	python scripts/data/prepare.py --domain $(DOMAIN)

data-validate:
	python scripts/data/validate.py --input data/processed/

data-split:
	python scripts/data/split.py --input data/processed/ --output data/splits/

data: data-prepare data-validate data-split
	dvc add data/splits/*.jsonl
	@echo "데이터 준비 완료"

# === 훈련 ===
train-sft:
	python scripts/train/train_sft.py --config configs/models/$(MODEL).yaml

train-dpo:
	python scripts/train/train_dpo.py --config configs/models/$(MODEL).yaml

sweep:
	python scripts/train/sweep.py --n-trials $(N_TRIALS)

train: train-sft
	@echo "SFT 훈련 완료"

# === 평가 ===
eval-benchmark:
	bash scripts/eval/run_benchmarks.sh

eval-compare:
	python scripts/eval/compare.py \
		--base outputs/eval_results/base/ \
		--finetuned outputs/eval_results/finetuned/ \
		--output outputs/reports/

eval: eval-benchmark eval-compare
	@echo "평가 완료 — 리포트: outputs/reports/"

# === 배포 ===
merge:
	python scripts/deploy/merge_lora.py

convert:
	bash scripts/deploy/convert_gguf.sh

register:
	bash scripts/deploy/register_ollama.sh

deploy: merge convert register
	@echo "배포 완료"

# === 서빙 ===
serve-dev:
	ollama run medical-llm:v1.0

serve-prod:
	docker compose up -d

# === 모니터링 ===
monitor:
	docker compose up -d prometheus grafana dcgm-exporter

# === 전체 파이프라인 ===
all: data train eval deploy
	@echo "전체 파이프라인 완료!"

# === 정리 ===
clean:
	rm -rf outputs/checkpoints/*
	rm -rf outputs/logs/*
	@echo "정리 완료"
```

### 10.2 엔드투엔드 실행 예시

```bash
# 전체 파이프라인 (데이터 → 훈련 → 평가 → 배포)
make all DOMAIN=medical MODEL=llama3-8b-lora

# 단계별 실행
make data DOMAIN=medical
make train MODEL=llama3-8b-lora
make eval
make deploy

# 하이퍼파라미터 탐색
make sweep N_TRIALS=10

# 서빙 시작
make serve-prod   # vLLM + Open-WebUI + 모니터링
make serve-dev    # Ollama 로컬 테스트
```

### 10.3 훈련 실패 자동 복구

```python
"""scripts/train/train_with_retry.py — 자동 복구 래퍼"""

import subprocess
import time
from pathlib import Path

def find_latest_checkpoint(output_dir):
    checkpoints = sorted(Path(output_dir).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return str(checkpoints[-1]) if checkpoints else None

def train_with_retry(config_path, max_retries=3):
    for attempt in range(max_retries):
        cmd = ["python", "scripts/train/train_sft.py", "--config", config_path]

        ckpt = find_latest_checkpoint("outputs/checkpoints/")
        if ckpt:
            cmd.extend(["--resume", ckpt])
            print(f"[시도 {attempt+1}] 체크포인트에서 재개: {ckpt}")
        else:
            print(f"[시도 {attempt+1}] 새로 시작")

        result = subprocess.run(cmd)
        if result.returncode == 0:
            print("훈련 성공!")
            return True

        print(f"실패. 30초 대기 후 재시도...")
        time.sleep(30)

    print(f"{max_retries}회 실패. 수동 확인 필요.")
    return False
```

### 10.4 GPU 전력/비용 자동 추적

```python
"""scripts/monitoring/power_tracker.py — GPU 전력 비용 추적"""

import subprocess
import time
import numpy as np
from datetime import datetime

class PowerTracker:
    def __init__(self, electricity_rate_krw=142):  # 원/kWh (한국 가정용)
        self.rate = electricity_rate_krw
        self.readings = []

    def read_power(self):
        result = subprocess.getoutput(
            "nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits"
        )
        return float(result.strip())

    def start(self):
        self.start_time = datetime.now()
        self.readings = []

    def record(self):
        self.readings.append((datetime.now(), self.read_power()))

    def stop(self):
        duration_hours = (datetime.now() - self.start_time).total_seconds() / 3600
        avg_watts = np.mean([w for _, w in self.readings])
        kwh = avg_watts * duration_hours / 1000
        cost_krw = kwh * self.rate

        return {
            "duration_hours": round(duration_hours, 2),
            "avg_watts": round(avg_watts, 1),
            "total_kwh": round(kwh, 3),
            "cost_krw": round(cost_krw, 0),
        }
```

---

## 11. 프로젝트 디렉토리 구조

```
llm-finetune-project/
├── README.md                    # 프로젝트 개요
├── Makefile                     # 자동화 명령어
├── Dockerfile                   # 훈련 환경 컨테이너
├── docker-compose.yml           # 서빙 + 모니터링 스택
├── requirements.in              # 직접 의존성
├── requirements.txt             # 잠금된 전체 의존성
├── dvc.yaml                     # DVC 파이프라인
├── dvc.lock                     # DVC 잠금 파일
│
├── configs/                     # 설정 파일
│   ├── models/                  # 모델/훈련 설정
│   │   ├── llama3-8b-medical.yaml
│   │   └── llama3-8b-korean.yaml
│   ├── eval/                    # 평가 설정
│   │   └── benchmarks.yaml
│   └── prometheus.yml           # 모니터링 설정
│
├── data/                        # 데이터 (DVC 추적)
│   ├── raw/                     # 원시 데이터
│   ├── processed/               # 전처리 완료
│   ├── splits/                  # 훈련/검증/테스트
│   │   ├── train.jsonl
│   │   ├── val.jsonl
│   │   └── test.jsonl
│   └── golden/                  # 품질 모니터링용
│       └── medical_golden_50.jsonl
│
├── scripts/                     # 실행 스크립트
│   ├── verify_env.py            # 환경 검증
│   ├── data/                    # 데이터 파이프라인
│   │   ├── prepare.py
│   │   ├── validate.py
│   │   └── split.py
│   ├── train/                   # 훈련
│   │   ├── train_sft.py
│   │   ├── train_dpo.py
│   │   ├── sweep.py
│   │   └── train_with_retry.py
│   ├── eval/                    # 평가
│   │   ├── run_benchmarks.sh
│   │   ├── compare.py
│   │   └── llm_judge.py
│   ├── deploy/                  # 배포
│   │   ├── merge_lora.py
│   │   ├── convert_gguf.sh
│   │   └── register_ollama.sh
│   └── monitoring/              # 모니터링
│       ├── quality_check.py
│       └── power_tracker.py
│
├── src/                         # 소스 코드 모듈
│   ├── data/                    # 데이터 유틸리티
│   ├── training/                # 훈련 유틸리티
│   ├── evaluation/              # 평가 유틸리티
│   └── tracking/                # MLflow 통합
│       └── mlflow_setup.py
│
├── models/                      # 모델 아티팩트
│   ├── adapters/                # LoRA 어댑터
│   ├── merged/                  # 병합 모델
│   └── gguf/                    # GGUF 파일
│
├── outputs/                     # 실행 출력
│   ├── checkpoints/             # 체크포인트
│   ├── logs/                    # 훈련 로그
│   ├── eval_results/            # 벤치마크 결과
│   │   ├── base/
│   │   └── finetuned/
│   └── reports/                 # 비교 리포트
│       ├── comparison.json
│       ├── radar.png
│       └── bar.png
│
├── experiments/                 # 실험 기록
│   └── exp-001-medical-baseline/
│       ├── config.yaml
│       ├── metrics.json
│       └── notes.md
│
├── tools/                       # 외부 도구
│   └── llama.cpp/               # GGUF 변환용
│
└── tests/                       # 테스트
    ├── test_data_pipeline.py
    └── test_evaluation.py
```

---

## 12. 예상 결과 및 성공 기준

### 12.1 의료 도메인 예상 성과

| 지표 | 파인튜닝 전 (Llama-3.1-8B) | 파인튜닝 후 (예상) | 근거 |
|------|--------------------------|------------------|------|
| MedQA 정확도 | ~45-50% | **65-75%** | John Snow Labs 8B 사례 참조 |
| PubMedQA 정확도 | ~55-60% | **70-80%** | BioBERT 78% 수준 목표 |
| 의료 Q&A 응답 품질 | 3.0/5.0 | **4.0+/5.0** | LLM-as-Judge 기준 |
| 할루시네이션 비율 | ~30% | **<15%** | 50% 감소 목표 |
| MMLU (forgetting 감시) | ~65% | **>60%** | 5% 이내 하락 허용 |

### 12.2 한국어 범용 예상 성과

| 지표 | 파인튜닝 전 | 파인튜닝 후 (예상) |
|------|-----------|------------------|
| KMMLU 정확도 | ~40-45% | **50-60%** |
| Ko-HellaSwag | ~55% | **60-65%** |
| 한국어 응답 유창성 | 3.0/5.0 | **4.0+/5.0** |

### 12.3 인프라/운영 성공 기준

| 기준 | 목표 |
|------|------|
| 8GB GPU에서 7B 모델 훈련 | VRAM < 8.0 GB (피크) |
| 훈련 시간 (52K, 3 에포크, RTX 4060) | < 3시간 |
| GGUF 변환 후 추론 속도 (Q4_K_M) | > 40 tokens/sec |
| 벤치마크 자동 실행 | 스크립트 1회 실행으로 전/후 비교 완료 |
| 서빙 응답 시간 (TTFT) | < 500ms |
| MLflow에 실험 기록 | 모든 하이퍼파라미터/메트릭 자동 기록 |
| Docker Compose 배포 | `docker compose up` 1회로 전체 스택 기동 |

### 12.4 비용 분석

| 항목 | 비용 |
|------|------|
| 훈련 전기요금 (RTX 4060, 3시간) | ~600원 |
| 훈련 전기요금 (RTX 4090, 1시간) | ~500원 |
| Ollama 추론 서빙 (24시간) | ~3,000원/일 (전기요금만) |
| GPT-4 API 동일 작업 (1,000 질의) | ~$10-50 (15,000~75,000원) |
| **절감율** | **추론 비용 90%+ 절감** |

### 12.5 확인 가능한 데모 시나리오

1. **Ollama 대화 테스트**: 터미널에서 `ollama run medical-llm`으로 의료 질문 응답
2. **Open-WebUI 채팅**: 브라우저(http://localhost:3000)에서 웹 채팅 인터페이스
3. **벤치마크 비교 차트**: `outputs/reports/radar.png` — 레이더 차트로 성능 향상 시각화
4. **MLflow 대시보드**: http://localhost:5000 — 실험 히스토리, 하이퍼파라미터 비교
5. **Grafana 모니터링**: http://localhost:3001 — GPU 사용률, 추론 지연시간 실시간 그래프

---

## 13. 참고 자료

### 리서치 문서 (프로젝트 내)

| 파일 | 내용 |
|------|------|
| `research/01-open-datasets.md` | 도메인별 오픈 데이터셋 상세 조사 |
| `research/02-finetuning-frameworks.md` | Unsloth/Axolotl/Torchtune/LLaMA-Factory 비교 |
| `research/03-mlops-experiment-tracking.md` | MLflow/W&B/DVC/모델 레지스트리 조사 |
| `research/04-evaluation-benchmarks.md` | lm-eval-harness, 도메인 벤치마크, LLM-as-Judge |
| `research/05-serving-monitoring.md` | vLLM/Ollama/TGI 비교, Prometheus/Grafana |
| `research/06-llmops-pipeline-automation.md` | CI/CD, 하이퍼파라미터 탐색, 재현성 |

### 외부 참고 자료

- Unsloth 공식 문서: https://unsloth.ai/docs
- EleutherAI lm-evaluation-harness: https://github.com/EleutherAI/lm-evaluation-harness
- MLflow 공식 문서: https://mlflow.org/docs/latest/
- DVC 공식 문서: https://dvc.org/doc
- vLLM 문서: https://docs.vllm.ai
- Open-WebUI: https://docs.openwebui.com
- HuggingFace Hub: https://huggingface.co/docs/hub/

---

*본 명세서는 `plan.md` v1.0을 기반으로, 6건의 병렬 웹 리서치 결과를 종합하여 작성되었습니다.*
*2026-03-05 기준. LLM 생태계는 빠르게 변화하므로 도구 버전과 벤치마크는 최신 공식 문서를 병행 참조하시기 바랍니다.*
