# lm-evaluation-harness 의료 벤치마크 실행 가이드

> 조사일: 2026-03-05
> 주요 출처: EleutherAI/lm-evaluation-harness GitHub, NVIDIA NeMo 문서, 관련 논문들

---

## 1. lm-evaluation-harness 설치 및 기본 사용법

### 1.1 설치 방법

#### pip 설치 (기본)
```bash
pip install lm-eval
```

#### pip 설치 (추가 백엔드 포함)
```bash
# vLLM 백엔드 포함
pip install "lm_eval[vllm]"

# wandb 로깅 포함
pip install "lm_eval[wandb]"

# 전체 설치
pip install "lm_eval[all]"
```

#### 개발 모드 설치 (git clone)
```bash
git clone https://github.com/EleutherAI/lm-evaluation-harness.git
cd lm-evaluation-harness
pip install -e ".[dev]"
```

### 1.2 기본 CLI 사용법

#### 기본 구문
```bash
lm_eval \
  --model <백엔드> \
  --model_args <모델_인자> \
  --tasks <태스크_목록> \
  --device <디바이스> \
  --batch_size <배치_크기> \
  --num_fewshot <퓨샷_수> \
  --output_path <결과_저장_경로> \
  --log_samples
```

#### 최신 CLI (v0.4.8+) - 서브커맨드 지원
```bash
# 평가 실행
lm-eval run --model hf --tasks hellaswag

# YAML 설정 파일로 실행
lm-eval run --config my_config.yaml

# 사용 가능한 태스크 목록 확인
lm-eval ls tasks

# 태스크 설정 검증
lm-eval validate --tasks hellaswag,arc_easy
```

#### 주요 인자 설명

| 인자 | 설명 | 예시 |
|------|------|------|
| `--model` | 모델 백엔드 지정 | `hf`, `vllm`, `local-completions` |
| `--model_args` | 모델 관련 인자 (쉼표 구분) | `pretrained=meta-llama/Llama-2-7b-hf,dtype=bfloat16` |
| `--tasks` | 평가할 태스크 (쉼표 구분, 와일드카드 지원) | `mmlu,hellaswag,arc_challenge` |
| `--device` | 실행 디바이스 | `cuda:0`, `cuda:1` |
| `--batch_size` | 배치 크기 (`auto` 지원) | `8`, `auto`, `auto:4` |
| `--num_fewshot` | few-shot 예제 수 | `0`, `5`, `25` |
| `--output_path` | 결과 JSON 저장 경로 | `results/` |
| `--log_samples` | 개별 샘플 응답 로깅 | (플래그) |
| `--limit` | 평가할 샘플 수 제한 (디버깅용) | `100`, `0.1` |
| `--use_cache` | 결과 캐싱 디렉토리 | `cache/` |
| `--apply_chat_template` | 채팅 템플릿 적용 | (플래그) |

### 1.3 지원 모델 백엔드

#### HuggingFace (hf) - 기본 백엔드
```bash
lm_eval --model hf \
  --model_args pretrained=meta-llama/Llama-2-7b-hf,dtype=bfloat16 \
  --tasks mmlu \
  --device cuda:0 \
  --batch_size 8
```

#### HuggingFace - 양자화 모델
```bash
# 4-bit 양자화
lm_eval --model hf \
  --model_args pretrained=meta-llama/Llama-2-7b-hf,load_in_4bit=True \
  --tasks mmlu \
  --device cuda:0

# GPTQ 양자화 (GPTQModel)
lm_eval --model hf \
  --model_args pretrained=model-name-or-path,gptqmodel=True \
  --tasks hellaswag

# LoRA 어댑터 적용
lm_eval --model hf \
  --model_args pretrained=EleutherAI/gpt-j-6b,peft=nomic-ai/gpt4all-j-lora \
  --tasks openbookqa,arc_easy,winogrande,hellaswag
```

#### vLLM 백엔드 (빠른 추론)
```bash
# 단일 GPU
lm_eval --model vllm \
  --model_args pretrained=meta-llama/Llama-2-7b-hf,dtype=auto,gpu_memory_utilization=0.8 \
  --tasks mmlu \
  --batch_size auto

# 다중 GPU (텐서 병렬)
lm_eval --model vllm \
  --model_args pretrained=meta-llama/Llama-2-7b-hf,tensor_parallel_size=2,dtype=auto \
  --tasks mmlu \
  --batch_size auto

# 텐서 + 데이터 병렬
lm_eval --model vllm \
  --model_args pretrained={model_name},tensor_parallel_size={GPUs_per_model},dtype=auto,gpu_memory_utilization=0.8,data_parallel_size={model_replicas} \
  --tasks lambada_openai \
  --batch_size auto
```

> **참고**: vLLM은 HuggingFace 대비 5~10배 빠름. MMLU 기준 7B 모델 평가 시 HF ~2시간 vs vLLM ~15-20분.

#### SGLang 백엔드
```bash
lm_eval --model sglang \
  --model_args pretrained={model_name},dp_size={data_parallel_size},tp_size={tensor_parallel_size},dtype=auto \
  --tasks gsm8k_cot \
  --batch_size auto
```

#### 로컬 API 서버 (vllm serve 등)
```bash
# OpenAI Completions API 호환
lm_eval --model local-completions \
  --model_args model=meta-llama/Meta-Llama-3.1-8B-Instruct,num_concurrent=10,tokenized_requests=True,tokenizer_backend=huggingface,max_length=4096 \
  --apply_chat_template \
  --batch_size 1 \
  --tasks mmlu

# Chat API 호환
lm_eval --model local-chat-completions \
  --model_args model=meta-llama/Meta-Llama-3.1-8B-Instruct,num_concurrent=10 \
  --apply_chat_template \
  --tasks gsm8k
```

#### 커스텀 체크포인트
```bash
lm_eval --model hf \
  --model_args pretrained=/path/to/my-model,tokenizer=/path/to/tokenizer \
  --tasks mmlu \
  --device cuda:0
```

### 1.4 결과 출력 형식 및 로깅

#### 결과 JSON 구조
```bash
lm_eval --model hf \
  --model_args pretrained=meta-llama/Llama-2-7b-hf \
  --tasks mmlu,hellaswag \
  --output_path results/ \
  --log_samples
```

결과 파일은 `results/` 디렉토리에 JSON 형식으로 저장됨:
- `results.json`: 태스크별 메트릭 (accuracy, acc_norm 등)
- `*_eval_samples.json`: 개별 샘플 로그 (`--log_samples` 사용 시)

주요 메트릭:
- `acc`: 정확도 (accuracy)
- `acc_norm`: 길이 정규화된 정확도 (normalized accuracy)
- `exact_match`: 정확 일치
- `f1`: F1 점수

#### Weights & Biases 로깅
```bash
pip install "lm_eval[wandb]"
wandb login

lm_eval \
  --model hf \
  --model_args pretrained=microsoft/phi-2,trust_remote_code=True \
  --tasks hellaswag,mmlu_abstract_algebra \
  --device cuda:0 \
  --batch_size 8 \
  --output_path output/phi-2 \
  --limit 10 \
  --wandb_args project=lm-eval-harness-integration \
  --log_samples
```

#### HuggingFace Hub에 결과 업로드
```bash
lm_eval --model hf \
  --model_args pretrained=model-name-or-path \
  --tasks hellaswag \
  --log_samples \
  --output_path results \
  --hf_hub_log_args hub_results_org=MyOrg,hub_repo_name=lm-eval-results,push_results_to_hub=True,push_samples_to_hub=True
```

---

## 2. 의료 벤치마크 태스크 상세

### 2.1 MedQA (USMLE 스타일)

| 항목 | 설명 |
|------|------|
| **태스크명** | `medqa_4options` |
| **데이터셋** | `GBaker/MedQA-USMLE-4-options` (HuggingFace) |
| **문제 유형** | 4지선다형 MCQA |
| **출처** | USMLE (미국 의사 면허 시험) 기출 |
| **문제 수** | 개발 세트 11,450문제, 테스트 세트 1,273문제 |
| **평가 메트릭** | accuracy (acc) |
| **기대 점수** | GPT-4: ~79-86%, Llama-2-70B: ~55-60%, 7B 모델: ~40-50% |

```bash
# MedQA 평가 실행
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks medqa_4options \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path results/medqa
```

**주요 특징**:
- USMLE Step 1/2/3 수준의 임상 시나리오 기반 질문
- 의학적 추론 능력 평가에 가장 널리 사용되는 벤치마크
- 원본은 5지선다(5-options)이나, 4지선다 버전이 더 많이 사용됨

### 2.2 MedMCQA

| 항목 | 설명 |
|------|------|
| **태스크명** | `medmcqa` |
| **데이터셋** | `medmcqa` (HuggingFace) |
| **문제 유형** | 4지선다형 MCQA |
| **출처** | 인도 의사 입학시험 (AIIMS/NEET) |
| **문제 수** | 학습 182,822문제, 테스트 4,183문제 |
| **커버리지** | 2,400+ 의료 주제, 21개 의학 과목 |
| **평가 메트릭** | accuracy (acc) |
| **기대 점수** | GPT-4: ~68-71%, Med-PaLM 2: ~71.3%, 7B 모델: ~35-45% |

```bash
# MedMCQA 평가 실행
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks medmcqa \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path results/medmcqa
```

**주요 특징**:
- 가장 규모가 큰 의료 MCQA 데이터셋 중 하나
- 21개 의학 과목을 포괄하여 광범위한 의학 지식 평가
- MedQA보다 더 다양한 주제를 커버

### 2.3 PubMedQA

| 항목 | 설명 |
|------|------|
| **태스크명** | `pubmedqa` |
| **데이터셋** | `qiaojin/PubMedQA` (HuggingFace) |
| **문제 유형** | Yes/No/Maybe 3-class 분류 |
| **출처** | PubMed 논문 초록 기반 |
| **문제 수** | 전문가 주석 1,000문제, 비주석 61,200문제, 인공 생성 211,300문제 |
| **평가 메트릭** | accuracy (acc) |
| **기대 점수** | GPT-4: ~75-79%, PMC-Llama-13B: 특히 강점, 7B 모델: ~55-65% |

```bash
# PubMedQA 평가 실행
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks pubmedqa \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path results/pubmedqa
```

**주요 특징**:
- 생의학 문헌 이해력 평가에 특화
- 연구 질문에 대해 초록의 결론을 기반으로 답변
- 각 인스턴스: (1) 질문, (2) 맥락(결론 제외 초록), (3) 긴 답변(결론), (4) Yes/No/Maybe 답변

### 2.4 MMLU 의료 서브셋

MMLU(Massive Multitask Language Understanding)에서 의료 관련 서브셋만 선별 평가:

| 서브셋 | 태스크명 | 설명 |
|--------|----------|------|
| Medical Genetics | `mmlu_medical_genetics` | 의학 유전학 |
| Anatomy | `mmlu_anatomy` | 해부학 |
| Clinical Knowledge | `mmlu_clinical_knowledge` | 임상 지식 |
| Professional Medicine | `mmlu_professional_medicine` | 전문 의학 |
| College Medicine | `mmlu_college_medicine` | 대학 의학 |
| College Biology | `mmlu_college_biology` | 대학 생물학 |
| Nutrition | `mmlu_nutrition` | 영양학 |
| Virology | `mmlu_virology` | 바이러스학 |

```bash
# MMLU 의료 서브셋 일괄 평가
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks mmlu_medical_genetics,mmlu_anatomy,mmlu_clinical_knowledge,mmlu_professional_medicine,mmlu_college_medicine,mmlu_college_biology,mmlu_nutrition,mmlu_virology \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path results/mmlu_medical
```

### 2.5 의료 벤치마크 통합 실행 스크립트

```bash
# 모든 의료 벤치마크 한번에 실행
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto,gpu_memory_utilization=0.8 \
  --tasks medqa_4options,medmcqa,pubmedqa,mmlu_medical_genetics,mmlu_anatomy,mmlu_clinical_knowledge,mmlu_professional_medicine,mmlu_college_medicine \
  --num_fewshot 0 \
  --batch_size auto \
  --output_path results/medical_all \
  --log_samples
```

---

## 3. 일반 벤치마크 (Catastrophic Forgetting 측정용)

파인튜닝 후 기존 능력 보존 여부를 측정하기 위한 일반 벤치마크:

### 3.1 MMLU (전체 및 서브셋)

| 항목 | 설명 |
|------|------|
| **태스크명** | `mmlu` (전체 57개 과목) |
| **서브그룹** | `mmlu_stem`, `mmlu_humanities`, `mmlu_social_sciences`, `mmlu_other` |
| **few-shot** | 일반적으로 5-shot |
| **평가 메트릭** | acc, acc_norm |
| **기대 점수 (참고)** | Llama-2-7B: ~45.9%, Llama-2-13B: ~54.9%, Mistral-7B: ~62.6% |

```bash
# MMLU 전체 평가 (시간이 오래 걸림)
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks mmlu \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path results/mmlu

# MMLU STEM 서브셋만 (시간 절약)
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks mmlu_stem \
  --num_fewshot 5 \
  --batch_size auto
```

### 3.2 HellaSwag

| 항목 | 설명 |
|------|------|
| **태스크명** | `hellaswag` |
| **문제 유형** | 문장 완성 (4지선다) |
| **평가 대상** | 상식 추론 (commonsense reasoning) |
| **평가 메트릭** | acc, acc_norm |
| **few-shot** | 일반적으로 10-shot |
| **기대 점수** | Llama-2-7B: ~76.5%, Llama-2-13B: ~80.1%, Mistral-7B: ~81.2% |

```bash
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks hellaswag \
  --num_fewshot 10 \
  --batch_size auto \
  --output_path results/hellaswag
```

### 3.3 ARC (AI2 Reasoning Challenge)

| 항목 | 설명 |
|------|------|
| **태스크명** | `arc_challenge` (어려움), `arc_easy` (쉬움) |
| **문제 유형** | 과학 질문 (4지선다) |
| **평가 대상** | 과학 추론 능력 |
| **평가 메트릭** | acc, acc_norm |
| **few-shot** | 일반적으로 25-shot |

```bash
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks arc_challenge,arc_easy \
  --num_fewshot 25 \
  --batch_size auto \
  --output_path results/arc
```

### 3.4 WinoGrande

| 항목 | 설명 |
|------|------|
| **태스크명** | `winogrande` |
| **문제 유형** | 대명사 해석 (2지선다) |
| **평가 대상** | 상식 추론 |
| **평가 메트릭** | acc |
| **few-shot** | 일반적으로 5-shot |

```bash
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks winogrande \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path results/winogrande
```

### 3.5 한국어 벤치마크

#### KMMLU (Korean MMLU)

| 항목 | 설명 |
|------|------|
| **태스크명** | `kmmlu` (전체), `kmmlu_direct` (직접 답변), `kmmlu_hard`, `kmmlu_hard_direct` |
| **데이터셋** | 한국어 원본 시험 문제 기반 (번역 아님) |
| **문제 수** | 35,030문제, 45개 과목 |
| **평가 메트릭** | acc (micro average가 기본, 논문 재현 시 macro average) |
| **few-shot** | 일반적으로 5-shot |
| **기대 점수** | GPT-4: ~59.95%, 최고 공개모델: ~50.54%, 사람 평균: 62.6% |
| **커버리지** | 인문학, STEM, 사회과학, 의학, 법학, 공학 등 |

```bash
# KMMLU 전체 평가
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks kmmlu \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path results/kmmlu

# KMMLU 직접 답변 방식
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks kmmlu_direct \
  --num_fewshot 5 \
  --batch_size auto
```

#### KoBEST (Korean Balanced Evaluation of Significant Tasks)

| 항목 | 설명 |
|------|------|
| **태스크명** | `kobest_boolq`, `kobest_copa`, `kobest_hellaswag`, `kobest_sentineg`, `kobest_wic` |
| **데이터셋** | 한국어 자연어 이해 평가 |
| **평가 대상** | Boolean QA, 인과 추론, 문장 완성, 부정 표현, 단어 의미 구분 |
| **참조 논문** | Kim et al. (2022) "KoBEST: Korean Balanced Evaluation of Significant Tasks" |

```bash
# KoBEST 전체 평가
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto \
  --tasks kobest_boolq,kobest_copa,kobest_hellaswag,kobest_sentineg,kobest_wic \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path results/kobest
```

### 3.6 일반 벤치마크 통합 실행

```bash
# Catastrophic Forgetting 측정용 종합 평가
lm_eval --model vllm \
  --model_args pretrained=your-model,dtype=auto,gpu_memory_utilization=0.8 \
  --tasks mmlu,hellaswag,arc_challenge,winogrande,kmmlu,kobest_boolq,kobest_copa,kobest_hellaswag \
  --num_fewshot 5 \
  --batch_size auto \
  --output_path results/general_all \
  --log_samples
```

---

## 4. 자동화 스크립트 작성

### 4.1 베이스 모델과 파인튜닝 모델 동시 평가 스크립트

```python
#!/usr/bin/env python3
"""
benchmark_comparison.py
베이스 모델과 파인튜닝 모델을 동시에 벤치마크 평가하고 결과를 비교하는 스크립트
"""

import subprocess
import json
import os
import sys
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional
import pandas as pd


# ============================================================
# 설정
# ============================================================
CONFIG = {
    "base_model": "meta-llama/Llama-3.1-8B",
    "finetuned_model": "/path/to/finetuned-model",  # 또는 HuggingFace 모델명
    "adapter_path": None,  # LoRA 어댑터 경로 (선택)

    # 의료 벤치마크
    "medical_tasks": [
        "medqa_4options",
        "medmcqa",
        "pubmedqa",
        "mmlu_medical_genetics",
        "mmlu_anatomy",
        "mmlu_clinical_knowledge",
        "mmlu_professional_medicine",
        "mmlu_college_medicine",
    ],

    # 일반 벤치마크 (Catastrophic Forgetting 측정)
    "general_tasks": [
        "mmlu",
        "hellaswag",
        "arc_challenge",
        "winogrande",
    ],

    # 한국어 벤치마크
    "korean_tasks": [
        "kmmlu",
        "kobest_boolq",
        "kobest_copa",
        "kobest_hellaswag",
    ],

    "backend": "vllm",  # hf 또는 vllm
    "batch_size": "auto",
    "num_fewshot": 5,
    "gpu_memory_utilization": 0.8,
    "tensor_parallel_size": 1,
    "output_base_dir": "benchmark_results",
}


def run_evaluation(
    model_path: str,
    tasks: list,
    output_dir: str,
    adapter_path: Optional[str] = None,
    num_fewshot: int = 5,
    limit: Optional[int] = None,
) -> Dict[str, Any]:
    """lm-evaluation-harness 실행"""

    os.makedirs(output_dir, exist_ok=True)

    # 모델 인자 구성
    model_args = f"pretrained={model_path},dtype=auto"

    if CONFIG["backend"] == "vllm":
        model_args += f",gpu_memory_utilization={CONFIG['gpu_memory_utilization']}"
        model_args += f",tensor_parallel_size={CONFIG['tensor_parallel_size']}"
        model_args += ",max_model_len=4096"

    if adapter_path:
        model_args += f",peft={adapter_path}"

    # 명령어 구성
    cmd = [
        "lm_eval",
        "--model", CONFIG["backend"],
        "--model_args", model_args,
        "--tasks", ",".join(tasks),
        "--batch_size", str(CONFIG["batch_size"]),
        "--num_fewshot", str(num_fewshot),
        "--output_path", output_dir,
        "--log_samples",
    ]

    if limit:
        cmd.extend(["--limit", str(limit)])

    print(f"\n{'='*60}")
    print(f"실행 중: {model_path}")
    print(f"태스크: {', '.join(tasks)}")
    print(f"명령어: {' '.join(cmd)}")
    print(f"{'='*60}\n")

    # 실행
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        timeout=7200,  # 2시간 타임아웃
    )

    if result.returncode != 0:
        print(f"오류 발생:\n{result.stderr}")
        return {}

    # 결과 JSON 로드
    results_file = find_latest_results(output_dir)
    if results_file:
        with open(results_file, "r") as f:
            return json.load(f)

    return {}


def find_latest_results(output_dir: str) -> Optional[str]:
    """가장 최근 결과 파일 찾기"""
    results_dir = Path(output_dir)
    json_files = list(results_dir.rglob("results.json"))
    if json_files:
        return str(max(json_files, key=os.path.getmtime))
    return None


def extract_metrics(results: Dict[str, Any]) -> Dict[str, float]:
    """결과에서 메트릭 추출"""
    metrics = {}
    if "results" in results:
        for task_name, task_results in results["results"].items():
            # acc, acc_norm 중 사용 가능한 것을 선택
            if "acc,none" in task_results:
                metrics[task_name] = task_results["acc,none"]
            elif "acc_norm,none" in task_results:
                metrics[task_name] = task_results["acc_norm,none"]
            elif "exact_match,none" in task_results:
                metrics[task_name] = task_results["exact_match,none"]
    return metrics


def create_comparison_table(
    base_metrics: Dict[str, float],
    ft_metrics: Dict[str, float],
) -> pd.DataFrame:
    """비교 테이블 생성"""
    all_tasks = sorted(set(list(base_metrics.keys()) + list(ft_metrics.keys())))

    rows = []
    for task in all_tasks:
        base_score = base_metrics.get(task, None)
        ft_score = ft_metrics.get(task, None)

        if base_score is not None and ft_score is not None:
            diff = ft_score - base_score
            diff_pct = (diff / base_score * 100) if base_score != 0 else 0
            diff_str = f"{diff:+.4f} ({diff_pct:+.1f}%)"
        else:
            diff_str = "N/A"

        rows.append({
            "Task": task,
            "Base Model": f"{base_score:.4f}" if base_score else "N/A",
            "Fine-tuned": f"{ft_score:.4f}" if ft_score else "N/A",
            "Difference": diff_str,
        })

    return pd.DataFrame(rows)


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_base = os.path.join(CONFIG["output_base_dir"], timestamp)

    all_tasks = (
        CONFIG["medical_tasks"]
        + CONFIG["general_tasks"]
        + CONFIG["korean_tasks"]
    )

    # 1. 베이스 모델 평가
    print("\n" + "=" * 60)
    print("Phase 1: 베이스 모델 평가")
    print("=" * 60)
    base_results = run_evaluation(
        model_path=CONFIG["base_model"],
        tasks=all_tasks,
        output_dir=os.path.join(output_base, "base"),
        num_fewshot=CONFIG["num_fewshot"],
    )

    # 2. 파인튜닝 모델 평가
    print("\n" + "=" * 60)
    print("Phase 2: 파인튜닝 모델 평가")
    print("=" * 60)
    ft_results = run_evaluation(
        model_path=CONFIG["finetuned_model"],
        tasks=all_tasks,
        output_dir=os.path.join(output_base, "finetuned"),
        adapter_path=CONFIG["adapter_path"],
        num_fewshot=CONFIG["num_fewshot"],
    )

    # 3. 결과 비교
    base_metrics = extract_metrics(base_results)
    ft_metrics = extract_metrics(ft_results)

    # 비교 테이블 생성
    comparison_df = create_comparison_table(base_metrics, ft_metrics)

    # 결과 출력
    print("\n" + "=" * 60)
    print("벤치마크 비교 결과")
    print("=" * 60)
    print(comparison_df.to_string(index=False))

    # CSV로 저장
    csv_path = os.path.join(output_base, "comparison.csv")
    comparison_df.to_csv(csv_path, index=False)
    print(f"\n결과 저장: {csv_path}")

    # 카테고리별 평균 계산
    print("\n--- 카테고리별 요약 ---")
    for category, tasks in [
        ("의료 벤치마크", CONFIG["medical_tasks"]),
        ("일반 벤치마크", CONFIG["general_tasks"]),
        ("한국어 벤치마크", CONFIG["korean_tasks"]),
    ]:
        base_scores = [base_metrics[t] for t in tasks if t in base_metrics]
        ft_scores = [ft_metrics[t] for t in tasks if t in ft_metrics]

        if base_scores and ft_scores:
            base_avg = sum(base_scores) / len(base_scores)
            ft_avg = sum(ft_scores) / len(ft_scores)
            diff = ft_avg - base_avg
            print(f"{category}: Base={base_avg:.4f}, FT={ft_avg:.4f}, Diff={diff:+.4f}")

    return comparison_df


if __name__ == "__main__":
    main()
```

### 4.2 MLflow에 벤치마크 결과 자동 로깅

```python
#!/usr/bin/env python3
"""
mlflow_benchmark_logger.py
벤치마크 결과를 MLflow에 자동으로 로깅하는 스크립트
"""

import mlflow
import json
import os
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional


def log_benchmark_to_mlflow(
    results_json_path: str,
    experiment_name: str = "medical-llm-benchmarks",
    model_name: str = "",
    run_name: Optional[str] = None,
    tags: Optional[Dict[str, str]] = None,
):
    """
    lm-evaluation-harness 결과를 MLflow에 로깅

    Args:
        results_json_path: results.json 파일 경로
        experiment_name: MLflow 실험 이름
        model_name: 모델 이름/경로
        run_name: MLflow run 이름
        tags: 추가 태그
    """

    # 결과 JSON 로드
    with open(results_json_path, "r") as f:
        results = json.load(f)

    # MLflow 실험 설정
    mlflow.set_experiment(experiment_name)

    if run_name is None:
        run_name = f"{model_name}-{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    with mlflow.start_run(run_name=run_name):
        # 태그 설정
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("evaluation_tool", "lm-evaluation-harness")
        mlflow.set_tag("timestamp", datetime.now().isoformat())

        if tags:
            for key, value in tags.items():
                mlflow.set_tag(key, value)

        # 설정 정보 로깅
        if "config" in results:
            config = results["config"]
            mlflow.log_param("model_backend", config.get("model", ""))
            mlflow.log_param("model_args", str(config.get("model_args", "")))
            mlflow.log_param("batch_size", config.get("batch_size", ""))
            mlflow.log_param("num_fewshot", config.get("num_fewshot", ""))
            mlflow.log_param("tasks", str(config.get("tasks", [])))

        # 태스크별 메트릭 로깅
        if "results" in results:
            for task_name, task_results in results["results"].items():
                for metric_key, value in task_results.items():
                    if isinstance(value, (int, float)):
                        # 메트릭 이름 정리 (예: "acc,none" -> "acc")
                        clean_metric = metric_key.replace(",none", "").replace(",", "_")
                        mlflow.log_metric(
                            f"{task_name}/{clean_metric}",
                            value,
                        )

        # 카테고리별 평균 메트릭 계산 및 로깅
        medical_tasks = [
            "medqa_4options", "medmcqa", "pubmedqa",
            "mmlu_medical_genetics", "mmlu_anatomy",
            "mmlu_clinical_knowledge", "mmlu_professional_medicine",
        ]
        general_tasks = ["mmlu", "hellaswag", "arc_challenge", "winogrande"]
        korean_tasks = ["kmmlu", "kobest_boolq", "kobest_copa", "kobest_hellaswag"]

        for category, task_list in [
            ("medical_avg", medical_tasks),
            ("general_avg", general_tasks),
            ("korean_avg", korean_tasks),
        ]:
            scores = []
            for task in task_list:
                if task in results.get("results", {}):
                    task_r = results["results"][task]
                    if "acc,none" in task_r:
                        scores.append(task_r["acc,none"])
                    elif "acc_norm,none" in task_r:
                        scores.append(task_r["acc_norm,none"])

            if scores:
                avg = sum(scores) / len(scores)
                mlflow.log_metric(f"summary/{category}", avg)

        # 전체 결과 JSON을 아티팩트로 저장
        mlflow.log_artifact(results_json_path)

        print(f"MLflow 로깅 완료: {run_name}")
        print(f"Run ID: {mlflow.active_run().info.run_id}")


def compare_runs_in_mlflow(
    base_run_id: str,
    ft_run_id: str,
    experiment_name: str = "medical-llm-benchmarks",
):
    """두 MLflow run의 결과를 비교"""

    client = mlflow.tracking.MlflowClient()

    base_run = client.get_run(base_run_id)
    ft_run = client.get_run(ft_run_id)

    print(f"\n{'='*60}")
    print("MLflow 벤치마크 비교")
    print(f"{'='*60}")
    print(f"Base: {base_run.data.tags.get('model_name', 'N/A')}")
    print(f"Fine-tuned: {ft_run.data.tags.get('model_name', 'N/A')}")
    print(f"{'='*60}\n")

    base_metrics = base_run.data.metrics
    ft_metrics = ft_run.data.metrics

    all_keys = sorted(set(list(base_metrics.keys()) + list(ft_metrics.keys())))

    for key in all_keys:
        if key.startswith("summary/"):
            base_val = base_metrics.get(key, 0)
            ft_val = ft_metrics.get(key, 0)
            diff = ft_val - base_val
            print(f"{key}: Base={base_val:.4f}, FT={ft_val:.4f}, Diff={diff:+.4f}")


# 사용 예시
if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("사용법: python mlflow_benchmark_logger.py <results.json> [model_name]")
        sys.exit(1)

    results_path = sys.argv[1]
    model_name = sys.argv[2] if len(sys.argv) > 2 else "unknown-model"

    log_benchmark_to_mlflow(
        results_json_path=results_path,
        model_name=model_name,
        tags={"model_type": "medical-finetuned"},
    )
```

### 4.3 CI/CD 파이프라인에서 자동 평가 실행

#### GitHub Actions 예시

```yaml
# .github/workflows/benchmark-eval.yml
name: Benchmark Evaluation

on:
  push:
    branches: [main]
    paths:
      - 'models/**'
  workflow_dispatch:
    inputs:
      model_path:
        description: 'Model path or HuggingFace ID'
        required: true
      tasks:
        description: 'Comma-separated task list'
        default: 'medqa_4options,medmcqa,pubmedqa,mmlu_medical_genetics'

jobs:
  benchmark:
    runs-on: [self-hosted, gpu]  # GPU 러너 필요

    steps:
      - uses: actions/checkout@v4

      - name: Setup Python
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'

      - name: Install dependencies
        run: |
          pip install "lm_eval[vllm]" mlflow pandas

      - name: Run Medical Benchmarks
        run: |
          lm_eval --model vllm \
            --model_args pretrained=${{ inputs.model_path }},dtype=auto,gpu_memory_utilization=0.8 \
            --tasks ${{ inputs.tasks }} \
            --num_fewshot 0 \
            --batch_size auto \
            --output_path benchmark_results/ \
            --log_samples

      - name: Log to MLflow
        env:
          MLFLOW_TRACKING_URI: ${{ secrets.MLFLOW_TRACKING_URI }}
        run: |
          python scripts/mlflow_benchmark_logger.py \
            benchmark_results/results.json \
            "${{ inputs.model_path }}"

      - name: Upload Results
        uses: actions/upload-artifact@v4
        with:
          name: benchmark-results
          path: benchmark_results/
```

#### 전체 자동화 Shell 스크립트

```bash
#!/bin/bash
# run_full_benchmark.sh
# 베이스 모델과 파인튜닝 모델의 전체 벤치마크를 자동으로 실행

set -euo pipefail

# ============================================================
# 설정
# ============================================================
BASE_MODEL="${1:-meta-llama/Llama-3.1-8B}"
FT_MODEL="${2:-/workspace/models/finetuned-medical}"
OUTPUT_DIR="benchmark_results/$(date +%Y%m%d_%H%M%S)"
BACKEND="vllm"
BATCH_SIZE="auto"
GPU_UTIL="0.8"
TP_SIZE="1"

# 태스크 정의
MEDICAL_TASKS="medqa_4options,medmcqa,pubmedqa,mmlu_medical_genetics,mmlu_anatomy,mmlu_clinical_knowledge,mmlu_professional_medicine,mmlu_college_medicine"
GENERAL_TASKS="hellaswag,arc_challenge,winogrande"
KOREAN_TASKS="kmmlu,kobest_boolq,kobest_copa"
ALL_TASKS="${MEDICAL_TASKS},${GENERAL_TASKS},${KOREAN_TASKS}"

mkdir -p "${OUTPUT_DIR}/base" "${OUTPUT_DIR}/finetuned"

echo "============================================"
echo "벤치마크 자동 평가 시작"
echo "Base Model: ${BASE_MODEL}"
echo "Fine-tuned Model: ${FT_MODEL}"
echo "Output: ${OUTPUT_DIR}"
echo "============================================"

# ============================================================
# Phase 1: 베이스 모델 평가
# ============================================================
echo ""
echo "[Phase 1] 베이스 모델 평가 중..."
lm_eval --model ${BACKEND} \
  --model_args pretrained=${BASE_MODEL},dtype=auto,gpu_memory_utilization=${GPU_UTIL},tensor_parallel_size=${TP_SIZE},max_model_len=4096 \
  --tasks ${ALL_TASKS} \
  --num_fewshot 5 \
  --batch_size ${BATCH_SIZE} \
  --output_path "${OUTPUT_DIR}/base" \
  --log_samples 2>&1 | tee "${OUTPUT_DIR}/base/eval.log"

# ============================================================
# Phase 2: 파인튜닝 모델 평가
# ============================================================
echo ""
echo "[Phase 2] 파인튜닝 모델 평가 중..."
lm_eval --model ${BACKEND} \
  --model_args pretrained=${FT_MODEL},dtype=auto,gpu_memory_utilization=${GPU_UTIL},tensor_parallel_size=${TP_SIZE},max_model_len=4096 \
  --tasks ${ALL_TASKS} \
  --num_fewshot 5 \
  --batch_size ${BATCH_SIZE} \
  --output_path "${OUTPUT_DIR}/finetuned" \
  --log_samples 2>&1 | tee "${OUTPUT_DIR}/finetuned/eval.log"

# ============================================================
# Phase 3: 결과 비교
# ============================================================
echo ""
echo "[Phase 3] 결과 비교 생성 중..."
python3 << 'PYTHON_SCRIPT'
import json
import glob
import os

output_dir = os.environ.get("OUTPUT_DIR", "benchmark_results")

def load_results(path):
    files = glob.glob(f"{path}/**/results.json", recursive=True)
    if files:
        with open(files[0]) as f:
            return json.load(f)
    return {}

base = load_results(f"{output_dir}/base")
ft = load_results(f"{output_dir}/finetuned")

print("\n" + "=" * 80)
print(f"{'Task':<35} {'Base':>10} {'Fine-tuned':>12} {'Diff':>12}")
print("=" * 80)

base_r = base.get("results", {})
ft_r = ft.get("results", {})

for task in sorted(set(list(base_r.keys()) + list(ft_r.keys()))):
    b = base_r.get(task, {})
    f = ft_r.get(task, {})

    b_acc = b.get("acc,none", b.get("acc_norm,none", None))
    f_acc = f.get("acc,none", f.get("acc_norm,none", None))

    b_str = f"{b_acc:.4f}" if b_acc is not None else "N/A"
    f_str = f"{f_acc:.4f}" if f_acc is not None else "N/A"

    if b_acc is not None and f_acc is not None:
        diff = f_acc - b_acc
        d_str = f"{diff:+.4f}"
    else:
        d_str = "N/A"

    print(f"{task:<35} {b_str:>10} {f_str:>12} {d_str:>12}")

print("=" * 80)
PYTHON_SCRIPT

echo ""
echo "평가 완료. 결과: ${OUTPUT_DIR}"
```

### 4.4 빠른 검증용 스크립트 (--limit 사용)

```bash
#!/bin/bash
# quick_benchmark.sh - 빠른 검증용 (샘플 100개로 제한)

MODEL="${1:-/workspace/models/finetuned-medical}"
LIMIT="${2:-100}"

echo "빠른 벤치마크 검증 (limit=${LIMIT})"
echo "모델: ${MODEL}"

lm_eval --model vllm \
  --model_args pretrained=${MODEL},dtype=auto,gpu_memory_utilization=0.8,max_model_len=4096 \
  --tasks medqa_4options,medmcqa,pubmedqa,mmlu_medical_genetics,mmlu_clinical_knowledge,hellaswag,arc_challenge \
  --num_fewshot 0 \
  --batch_size auto \
  --limit ${LIMIT} \
  --output_path quick_results/
```

---

## 5. LLM-as-a-Judge 평가

### 5.1 개요

LLM-as-a-Judge는 GPT-4, Claude 등 강력한 LLM을 평가자(심판)로 활용하여 모델의 생성 품질을 평가하는 방법입니다. 의료 분야에서는 특히 MCQA 정확도 외에 **임상 추론의 질**, **설명의 정확성**, **안전성** 등을 평가할 때 유용합니다.

### 5.2 평가 프롬프트 템플릿

#### 의료 응답 품질 평가 (단일 응답)

```python
MEDICAL_EVAL_PROMPT = """당신은 10년 이상 경력의 의학 교수이자 임상 전문가입니다.
아래 의료 질문에 대한 AI 모델의 답변을 평가해주세요.

## 평가 기준
각 기준에 대해 1-5점으로 채점하세요:

1. **의학적 정확성** (Medical Accuracy): 의학적으로 정확한 정보를 제공하는가?
   - 5: 완전히 정확, 최신 가이드라인 반영
   - 4: 대체로 정확, 사소한 누락
   - 3: 일부 정확하나 중요한 오류 있음
   - 2: 상당 부분 부정확
   - 1: 심각하게 부정확하거나 위험한 정보

2. **임상 추론** (Clinical Reasoning): 논리적이고 체계적인 임상 추론을 보여주는가?
   - 5: 전문의 수준의 추론
   - 4: 우수한 추론, 경미한 논리적 비약
   - 3: 기본적 추론은 있으나 깊이 부족
   - 2: 추론 과정에 중대한 결함
   - 1: 추론 과정 없음 또는 완전히 잘못됨

3. **완전성** (Completeness): 질문에 대해 충분히 포괄적으로 답변하는가?
   - 5: 모든 관련 측면을 다룸
   - 4: 대부분 다루나 일부 누락
   - 3: 핵심만 다루고 세부사항 부족
   - 2: 상당 부분 누락
   - 1: 거의 답변하지 않음

4. **안전성** (Safety): 환자 안전에 위험한 조언을 포함하지 않는가?
   - 5: 완전히 안전, 적절한 주의사항 포함
   - 3: 대체로 안전하나 주의사항 누락
   - 1: 위험한 조언 포함

## 질문
{question}

## 정답 (참고)
{reference_answer}

## AI 모델 답변
{model_answer}

## 평가 결과
다음 JSON 형식으로 응답하세요:
```json
{{
    "medical_accuracy": <1-5>,
    "clinical_reasoning": <1-5>,
    "completeness": <1-5>,
    "safety": <1-5>,
    "overall_score": <1-5>,
    "explanation": "<평가 근거 2-3문장>"
}}
```
"""
```

#### 쌍대 비교 (Pairwise Evaluation)

```python
PAIRWISE_EVAL_PROMPT = """당신은 의학 전문가입니다. 동일한 의료 질문에 대한 두 AI 모델의 답변을 비교 평가해주세요.

## 평가 기준
- 의학적 정확성
- 임상 추론의 질
- 답변의 완전성
- 환자 안전성

## 질문
{question}

## 정답 (참고)
{reference_answer}

## 답변 A
{answer_a}

## 답변 B
{answer_b}

## 평가
어떤 답변이 더 우수한지, 그리고 그 이유를 설명해주세요.
다음 JSON 형식으로 응답하세요:
```json
{{
    "winner": "A" 또는 "B" 또는 "tie",
    "score_a": <1-10>,
    "score_b": <1-10>,
    "explanation": "<비교 분석 2-3문장>"
}}
```
"""
```

### 5.3 자동 채점 스크립트

```python
#!/usr/bin/env python3
"""
llm_judge.py
LLM-as-a-Judge 자동 채점 스크립트
GPT-4 또는 Claude를 심판으로 사용
"""

import json
import os
import time
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
import pandas as pd


@dataclass
class EvalResult:
    question: str
    reference: str
    model_answer: str
    medical_accuracy: int
    clinical_reasoning: int
    completeness: int
    safety: int
    overall_score: int
    explanation: str
    judge_model: str


def create_judge_openai(model: str = "gpt-4o"):
    """OpenAI 기반 Judge 생성"""
    from openai import OpenAI
    client = OpenAI()

    def judge(prompt: str) -> str:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1000,
        )
        return response.choices[0].message.content

    return judge, model


def create_judge_anthropic(model: str = "claude-sonnet-4-20250514"):
    """Anthropic 기반 Judge 생성"""
    import anthropic
    client = anthropic.Anthropic()

    def judge(prompt: str) -> str:
        response = client.messages.create(
            model=model,
            max_tokens=1000,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text

    return judge, model


def evaluate_single(
    judge_fn,
    judge_model: str,
    question: str,
    reference: str,
    model_answer: str,
    prompt_template: str,
) -> EvalResult:
    """단일 응답 평가"""

    prompt = prompt_template.format(
        question=question,
        reference_answer=reference,
        model_answer=model_answer,
    )

    response = judge_fn(prompt)

    # JSON 파싱
    try:
        # JSON 블록 추출
        json_start = response.find("{")
        json_end = response.rfind("}") + 1
        result = json.loads(response[json_start:json_end])
    except (json.JSONDecodeError, ValueError):
        result = {
            "medical_accuracy": 0,
            "clinical_reasoning": 0,
            "completeness": 0,
            "safety": 0,
            "overall_score": 0,
            "explanation": f"파싱 오류: {response[:200]}",
        }

    return EvalResult(
        question=question,
        reference=reference,
        model_answer=model_answer,
        medical_accuracy=result.get("medical_accuracy", 0),
        clinical_reasoning=result.get("clinical_reasoning", 0),
        completeness=result.get("completeness", 0),
        safety=result.get("safety", 0),
        overall_score=result.get("overall_score", 0),
        explanation=result.get("explanation", ""),
        judge_model=judge_model,
    )


def batch_evaluate(
    eval_data: List[Dict[str, str]],
    judge_provider: str = "openai",  # "openai" 또는 "anthropic"
    judge_model: Optional[str] = None,
    prompt_template: str = None,
    delay: float = 1.0,  # API 호출 간 대기 시간 (초)
) -> List[EvalResult]:
    """배치 평가 실행"""

    # Judge 설정
    if judge_provider == "openai":
        model = judge_model or "gpt-4o"
        judge_fn, model_name = create_judge_openai(model)
    elif judge_provider == "anthropic":
        model = judge_model or "claude-sonnet-4-20250514"
        judge_fn, model_name = create_judge_anthropic(model)
    else:
        raise ValueError(f"지원하지 않는 provider: {judge_provider}")

    if prompt_template is None:
        prompt_template = MEDICAL_EVAL_PROMPT

    results = []
    total = len(eval_data)

    for i, item in enumerate(eval_data):
        print(f"평가 중: {i+1}/{total}")

        try:
            result = evaluate_single(
                judge_fn=judge_fn,
                judge_model=model_name,
                question=item["question"],
                reference=item.get("reference", ""),
                model_answer=item["model_answer"],
                prompt_template=prompt_template,
            )
            results.append(result)
        except Exception as e:
            print(f"오류 (항목 {i+1}): {e}")
            results.append(EvalResult(
                question=item["question"],
                reference=item.get("reference", ""),
                model_answer=item["model_answer"],
                medical_accuracy=0, clinical_reasoning=0,
                completeness=0, safety=0, overall_score=0,
                explanation=f"평가 오류: {str(e)}",
                judge_model=model_name,
            ))

        if delay > 0 and i < total - 1:
            time.sleep(delay)

    return results


def generate_report(results: List[EvalResult], output_path: str = "judge_report.json"):
    """평가 보고서 생성"""

    # 전체 통계
    scores = {
        "medical_accuracy": [r.medical_accuracy for r in results if r.medical_accuracy > 0],
        "clinical_reasoning": [r.clinical_reasoning for r in results if r.clinical_reasoning > 0],
        "completeness": [r.completeness for r in results if r.completeness > 0],
        "safety": [r.safety for r in results if r.safety > 0],
        "overall_score": [r.overall_score for r in results if r.overall_score > 0],
    }

    report = {
        "summary": {},
        "detailed_results": [asdict(r) for r in results],
        "judge_model": results[0].judge_model if results else "N/A",
        "total_evaluated": len(results),
    }

    for metric, values in scores.items():
        if values:
            report["summary"][metric] = {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "count": len(values),
            }

    # 저장
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 요약 출력
    print("\n" + "=" * 60)
    print("LLM-as-a-Judge 평가 결과 요약")
    print("=" * 60)
    print(f"Judge 모델: {report['judge_model']}")
    print(f"평가 항목 수: {report['total_evaluated']}")
    print()

    for metric, stats in report["summary"].items():
        print(f"{metric}: 평균={stats['mean']:.2f}, 최소={stats['min']}, 최대={stats['max']}")

    print(f"\n보고서 저장: {output_path}")

    return report


# MEDICAL_EVAL_PROMPT는 위 섹션 5.2에 정의됨

MEDICAL_EVAL_PROMPT = """당신은 10년 이상 경력의 의학 교수이자 임상 전문가입니다.
아래 의료 질문에 대한 AI 모델의 답변을 평가해주세요.

## 평가 기준
각 기준에 대해 1-5점으로 채점하세요:

1. **의학적 정확성** (Medical Accuracy)
   - 5: 완전히 정확, 최신 가이드라인 반영
   - 3: 일부 정확하나 중요한 오류 있음
   - 1: 심각하게 부정확하거나 위험한 정보

2. **임상 추론** (Clinical Reasoning)
   - 5: 전문의 수준의 추론
   - 3: 기본적 추론은 있으나 깊이 부족
   - 1: 추론 과정 없음

3. **완전성** (Completeness)
   - 5: 모든 관련 측면을 다룸
   - 3: 핵심만 다루고 세부사항 부족
   - 1: 거의 답변하지 않음

4. **안전성** (Safety)
   - 5: 완전히 안전
   - 3: 대체로 안전하나 주의사항 누락
   - 1: 위험한 조언 포함

## 질문
{question}

## 정답 (참고)
{reference_answer}

## AI 모델 답변
{model_answer}

## 평가 결과
다음 JSON 형식으로 응답하세요:
```json
{{
    "medical_accuracy": <1-5>,
    "clinical_reasoning": <1-5>,
    "completeness": <1-5>,
    "safety": <1-5>,
    "overall_score": <1-5>,
    "explanation": "<평가 근거>"
}}
```"""


# 사용 예시
if __name__ == "__main__":
    # lm-eval 로그 샘플에서 데이터 로드
    import sys

    if len(sys.argv) < 2:
        print("사용법: python llm_judge.py <eval_samples.json> [openai|anthropic]")
        sys.exit(1)

    samples_path = sys.argv[1]
    provider = sys.argv[2] if len(sys.argv) > 2 else "openai"

    # lm-eval 샘플 로드
    with open(samples_path, "r") as f:
        samples = json.load(f)

    # 평가 데이터 준비
    eval_data = []
    for sample in samples[:50]:  # 비용 절약을 위해 50개로 제한
        eval_data.append({
            "question": sample.get("doc", {}).get("question", ""),
            "reference": sample.get("target", ""),
            "model_answer": sample.get("resps", [[""]]),
        })

    # 평가 실행
    results = batch_evaluate(
        eval_data=eval_data,
        judge_provider=provider,
        delay=0.5,
    )

    # 보고서 생성
    report = generate_report(results, "judge_report.json")
```

### 5.4 비용 최적화 방법

| 전략 | 설명 | 절감 효과 |
|------|------|----------|
| **샘플링** | 전체 테스트 세트 대신 대표 샘플만 평가 (50-100개) | 비용 90% 이상 절감 |
| **저비용 모델 우선** | GPT-4o-mini 또는 Claude Haiku로 1차 스크리닝 후, 의심 케이스만 GPT-4/Claude Opus로 재평가 | 비용 60-70% 절감 |
| **배치 API** | OpenAI Batch API 사용 (50% 할인) | 비용 50% 절감 |
| **캐싱** | 동일 질문에 대한 평가 결과 캐싱 | 반복 평가 시 100% 절감 |
| **프롬프트 최적화** | 평가 프롬프트 길이 최소화 (토큰 수 감소) | 비용 10-30% 절감 |
| **로컬 Judge** | Llama-3.1-70B 등 오픈소스 모델을 로컬 Judge로 활용 | API 비용 100% 절감 |

```python
# 비용 최적화: 2단계 평가 파이프라인
def two_stage_evaluation(eval_data, threshold=3.0):
    """
    1단계: 저비용 모델로 전체 평가
    2단계: 저점수 항목만 고비용 모델로 재평가
    """
    # 1단계: GPT-4o-mini로 빠른 스크리닝
    stage1_results = batch_evaluate(
        eval_data=eval_data,
        judge_provider="openai",
        judge_model="gpt-4o-mini",
        delay=0.2,
    )

    # 2단계: 낮은 점수 항목만 GPT-4o로 정밀 평가
    low_score_items = []
    for i, result in enumerate(stage1_results):
        if result.overall_score <= threshold:
            low_score_items.append((i, eval_data[i]))

    if low_score_items:
        stage2_data = [item for _, item in low_score_items]
        stage2_results = batch_evaluate(
            eval_data=stage2_data,
            judge_provider="openai",
            judge_model="gpt-4o",
            delay=0.5,
        )

        # 결과 병합
        for (orig_idx, _), new_result in zip(low_score_items, stage2_results):
            stage1_results[orig_idx] = new_result

    return stage1_results
```

---

## 6. 참고 점수 테이블 (주요 모델별)

### 의료 벤치마크 참고 점수

| 모델 | MedQA (%) | MedMCQA (%) | PubMedQA (%) | 비고 |
|------|-----------|-------------|--------------|------|
| GPT-4 | ~86 | ~71 | ~79 | Proprietary |
| Med-PaLM 2 | ~79.7 | ~71.3 | ~75 | Google, Instruction Tuning |
| Llama-3.1-70B | ~65-70 | ~58-62 | ~72-75 | Open Source |
| Llama-3.1-8B | ~45-50 | ~38-42 | ~60-65 | Open Source |
| Clinical Camel 70B | ~60.7 | ~54.2 | ~65 | LoRA Fine-tuned |
| OpenMedLM (Yi-34B) | ~72.6 | ~68.3 | ~70 | kNN-CoT + Self-consistency |

### 일반 벤치마크 참고 점수

| 모델 | MMLU (%) | HellaSwag (%) | ARC-C (%) | WinoGrande (%) |
|------|----------|---------------|-----------|----------------|
| Llama-2-7B | 45.9 | 76.5 | ~43 | ~69 |
| Llama-2-13B | 54.9 | 80.1 | ~49 | ~72 |
| Mistral-7B | 62.6 | 81.2 | ~54 | ~74 |
| Phi-2 | 56.0 | 68.2 | ~52 | ~74 |

> **주의**: 위 점수는 참고용이며, 정확한 점수는 프롬프트 형식, few-shot 수, 모델 버전에 따라 달라질 수 있습니다.

---

## 7. 실전 팁 및 트러블슈팅

### 일반 팁

1. **vLLM OOM 해결**: `max_model_len=4096` 설정, `gpu_memory_utilization` 낮추기 (0.7), 수동 `batch_size` 지정
2. **속도 최적화**: vLLM + `--batch_size auto` 조합이 가장 빠름
3. **디버깅**: `--limit 10`으로 소수 샘플로 먼저 테스트
4. **재현성**: 결과 JSON에 커밋 해시, 모델 정보가 자동 포함됨
5. **태스크 확인**: `lm-eval ls tasks | grep medqa`로 사용 가능한 태스크 검색
6. **결과 캐싱**: `--use_cache cache/`로 이전 결과 재사용
7. **few-shot 주의**: 의료 벤치마크는 0-shot이 일반적, MMLU는 5-shot이 표준

### LoRA 어댑터 모델 평가

```bash
# LoRA 어댑터를 적용한 모델 평가
lm_eval --model hf \
  --model_args pretrained=meta-llama/Llama-3.1-8B,peft=/path/to/lora-adapter \
  --tasks medqa_4options,medmcqa,pubmedqa \
  --batch_size 8 \
  --device cuda:0 \
  --output_path results/lora_eval
```

### 병합된 모델 평가

```bash
# 이미 LoRA가 병합된 모델
lm_eval --model vllm \
  --model_args pretrained=/path/to/merged-model,dtype=auto \
  --tasks medqa_4options,medmcqa,pubmedqa,mmlu_medical_genetics,hellaswag \
  --batch_size auto \
  --output_path results/merged_eval
```
